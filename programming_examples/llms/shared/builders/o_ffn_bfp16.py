# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""O projection + residual + FFN with bfp16 GEMMs: one air.api kernel of 8 launches.

  1. pack      attn [S][E] bf16              -> pa, the O GEMM's packed bfp16 A
  2. O GEMM    pa x wo                        -> proj [S][E] bf16
  3. add       proj + x                       -> res1
  4. rmsp      RMSNorm(res1) * ffn_norm, packed -> pn (the normed activations are not written)
  5-6. gate|up two GEMMs pn x [gate | up] (weights interleaved per 64 columns), each with an epilogue that writes
               SiLU(gate) * up straight into ps, the down GEMM's packed bfp16 A (half of its K tiles each)
  7. down GEMM ps x wd                        -> down [S][E] bf16
  8. add       down + res1                    -> out [S * E]

The GEMMs are matrix_multiplication/bfp16_generated_asm's design (A and B in bfp16ebs8, f32 accumulation in L1,
generated AIE2P assembly microkernels); O and gate|up keep B in the memtiles with staggered columns, down streams A
and B (its B slice of all K does not fit a memtile). Weights are packed on the host once (pack_weights).

Args, in order: attn, wo, x, ffn_norm, wgu0, wgu1, wd (inputs), pa, proj, res1, pn, ps, down, out.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air
from air.api.types import bf16, i8, i32

from air_examples.matrix_multiplication.bfp16_generated_asm import gemm as bg
from air_examples.llms.shared.builders.o_ffn_multi import _emit_add

KERNELS = Path(__file__).resolve().parents[1] / "kernels_bfp16"
GEMM_DIR = Path(bg.__file__).resolve().parent

ACC = 8192  # elements per half of every GEMM's core C buffer: the largest tile (64 x 128, 128 x 64)
STRIP = 4608  # bytes of one 64 x 64 packed bfp16 A strip
PS = (
    STRIP // 2
)  # the same as bf16 slots (ps is written by the epilogues as 16-bit data)


class Shapes:
    """The four GEMMs of a layer with sequence S, embedding E and FFN hidden size H."""

    def __init__(self, seq, emb, hidden):
        self.S, self.E, self.H = seq, emb, hidden
        assert seq % 512 == 0 and emb % 1024 == 0 and hidden % 2048 == 0
        self.o = bg.Config(seq, emb, emb, tm=64, tn=128, nch=3)
        # each gate|up GEMM covers half of H: its N = H / 2 gate + H / 2 up columns, interleaved per 64
        self.gu = bg.Config(seq, emb, hidden, tm=64, tn=128, nch=2)
        self.d = bg.Config(seq, hidden, emb, tm=128, tn=64, order="s")


def kernel_objects(emb):
    """The objects the kernel links, built in the current directory: the generated microkernels for the two tiles,
    the GEMMs' C helpers, the pack, fused RMSNorm + pack and SwiGLU epilogue kernels."""
    from air_examples.llms.shared.infra.external_kernels import _compile_kernel

    for tm, tn in ((64, 128), (128, 64)):
        name = f"gemm_{tm}x{tn}"
        if Path(f"{name}.o").exists():
            continue
        subprocess.check_call(
            [
                sys.executable,
                str(GEMM_DIR / "gen" / "g2.py"),
                "--m",
                str(tm),
                "--k",
                "64",
                "--n",
                str(tn),
                "--half",
                str(tm * tn // 2),
                "--max-bundles",
                "3000",
                "--name",
                name,
                "--obj-asm",
                f"{name}.s",
            ],
            stdout=subprocess.DEVNULL,
        )
        peano = os.environ["PEANO_INSTALL_DIR"]
        subprocess.check_call(
            [
                os.path.join(peano, "bin", "clang"),
                "--target=aie2p-none-unknown-elf",
                "-c",
                f"{name}.s",
                "-o",
                f"{name}.o",
            ]
        )
    _compile_kernel(GEMM_DIR / "kernels.cc", "bfp16_gemm_helpers.o")
    _compile_kernel(KERNELS / "pack_a.cc", "pack_a.o")
    _compile_kernel(KERNELS / "rmsp.cc", f"rmsp_{emb}.o", [f"-DRMSP_N={emb}"])
    _compile_kernel(KERNELS / "swiglu_pack.cc", "swiglu_pack.o")


def emit_pack(A, P, M, K, pack, kc=256):
    """P = packed bfp16 A of the bf16 [M][K] A (the GEMM's [M/64][K/64][4 x 1152 B] layout). Column x takes the
    64-row tile j * 8 + x, kc columns at a time; core y packs its 16 rows (pack_a16) into 1152 B per K tile.
    """
    assert M % 512 == 0 and K % kc == 0 and kc % 64 == 0
    KT, nkt, S = K // 64, kc // 64, 1152
    inl3, outl3 = air.channel("PkInL3", size=[8]), air.channel("PkOutL3", size=[8])
    toc = air.channel("PkToCore", size=[8, 4])
    fromc = air.channel("PkFromCore", size=[8, 4])
    with air.segment(name="pk_seg") as seg:

        @seg.body
        def _():
            l2in = [
                air.alloc([64, kc], bf16, scope=seg.private(), column=x)
                for x in range(8)
            ]
            l2out = [
                air.alloc([nkt, 4, S], i8, scope=seg.private(), column=x)
                for x in range(8)
            ]
            # DDR side: a tile's packed bytes for kc columns are one contiguous run of nkt * 4 * S
            for j in air.sequential(M // 512):
                for c in air.sequential(K // kc):
                    for x in range(8):
                        r = (j * 8 + x) * 64
                        inl3.put(A[r : r + 64, c * kc : c * kc + kc], indices=[x])
                    for x in range(8):
                        o = ((j * 8 + x) * KT + c * nkt) * 4 * S
                        outl3.get(P[o : o + nkt * 4 * S], indices=[x])
            # memtile side: 16 rows to each core of the column, the cores' slices back in [kt][m2] order
            for j in air.sequential(M // 512):
                for c in air.sequential(K // kc):
                    for x in range(8):
                        inl3.get(l2in[x], indices=[x])
                        for y in range(4):
                            toc.put(l2in[x][y * 16 : (y + 1) * 16, :], indices=[x, y])
                        for y in range(4):
                            fromc.get(l2out[x][:, y, :], indices=[x, y])
                        outl3.put(l2out[x], indices=[x])
            with air.herd([range(8), range(4)], name="pk_herd", shape=(8, 4)) as h:

                @h.body
                def _(tx, ty):
                    for j in air.sequential(M // 512):
                        for c in air.sequential(K // kc):
                            t_in = air.alloc([16, kc], bf16, scope=h.private())
                            t_out = air.alloc([nkt, S], i8, scope=h.private())
                            toc.get(t_in, indices=[tx, ty])
                            pack(t_in, t_out, nkt)
                            fromc.put(t_out, indices=[tx, ty])


def emit_rmsp(X, W, P, M, K, rmsp):
    """P = packed bfp16 of RMSNorm(X) * W for a bf16 [M][K] X (rmsp8: f32 reduction, bf16 epilogue, as the
    weighted_rms_norm example). Column x takes the 64-row tile j * 8 + x in two halves h; core y gets the 8 rows
    y * 16 + h * 8 .. (its A rows m2 = y, m1 = h), and the memtile scatters its 72 B slots into the A layout.
    """
    KT, S = K // 64, 72
    inl3, outl3 = air.channel("RpInL3", size=[8]), air.channel("RpOutL3", size=[8])
    wl3 = air.channel("RpWL3", size=[8])
    toc, fromc = air.channel("RpToCore", size=[8, 4]), air.channel(
        "RpFromCore", size=[8, 4]
    )
    wtoc = air.channel("RpWToCore", size=[8, 1], broadcast_shape=[8, 4])
    # rows of a 64-row tile in (h, y, r) order: row y * 16 + h * 8 + r
    Xv = X.reshape(M // 64, 4, 2, 8, K)
    with air.segment(name="rp_seg") as seg:

        @seg.body
        def _():
            l2in = [
                air.alloc([64, K], bf16, scope=seg.private(), column=x)
                for x in range(8)
            ]
            l2out = [
                air.alloc([KT, 4, 8, 2, S], i8, scope=seg.private(), column=x)
                for x in range(8)
            ]
            l2w = [
                air.alloc([K], bf16, scope=seg.private(), column=x) for x in range(8)
            ]
            # DDR side (one transfer per tile and direction)
            for x in range(8):
                wl3.put(W, indices=[x])
            for j in air.sequential(M // 512):
                for x in range(8):
                    t = j * 8 + x
                    inl3.put(
                        Xv[t : t + 1, :, :, :, :].transpose(0, 2, 1, 3, 4), indices=[x]
                    )
                for x in range(8):
                    o = (j * 8 + x) * KT * STRIP
                    outl3.get(P[o : o + KT * STRIP], indices=[x])
            # memtile side
            for x in range(8):
                wl3.get(l2w[x], indices=[x])
                wtoc.put(l2w[x], indices=[x, 0])
            for j in air.sequential(M // 512):
                for x in range(8):
                    inl3.get(l2in[x], indices=[x])
                    for hh in range(2):
                        for y in range(4):
                            r = (hh * 4 + y) * 8
                            toc.put(l2in[x][r : r + 8, :], indices=[x, y])
                        for y in range(4):
                            fromc.get(l2out[x][:, y, :, hh, :], indices=[x, y])
                    outl3.put(l2out[x], indices=[x])
            with air.herd([range(8), range(4)], name="rp_herd", shape=(8, 4)) as h:

                @h.body
                def _(tx, ty):
                    w1 = air.alloc([K], bf16, scope=h.private())
                    wtoc.get(w1, indices=[tx, ty])
                    for j in air.sequential(M // 512):
                        for hh in air.sequential(2):
                            t_in = air.alloc([8, K], bf16, scope=h.private())
                            t_out = air.alloc([KT * 8 * S], i8, scope=h.private())
                            toc.get(t_in, indices=[tx, ty])
                            rmsp(t_in, w1, t_out)
                            fromc.put(t_out, indices=[tx, ty])


def build_o_ffn_bfp16(seq=2048, emb=2048, hidden=8192):
    """The kernel (an air.api launch of 8 bodies) as an MLIR module; its objects come from kernel_objects(emb)."""
    sh = Shapes(seq, emb, hidden)
    S, E, H = seq, emb, hidden
    o, gu, d = sh.o, sh.gu, sh.d
    k_mm = bg.kernels("gemm_64x128.o", "gemm_64x128", "bfp16_gemm_helpers.o")
    k_dn = bg.kernels("gemm_128x64.o", "gemm_128x64", "bfp16_gemm_helpers.o")
    pack = air.extern("pack_a16", link_with="pack_a.o", scalars=[i32])
    rmsp = air.extern("rmsp8", link_with=f"rmsp_{emb}.o")
    swiglu = air.extern("swiglu_pack_c", link_with="swiglu_pack.o")

    attn = air.tensor([S, E], bf16, name="attn")
    wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    x = air.tensor([S, E], bf16, name="x")
    ffn_norm = air.tensor([E], bf16, name="ffn_norm")
    wgu = [
        air.tensor([gu.gn, gu.hn, gu.kt * gu.b_tile], i8, name=f"wgu{h}")
        for h in range(2)
    ]
    wd = air.tensor([d.gn, d.hn, d.kt * d.b_tile], i8, name="wd")
    pa = air.tensor([S * E * 9 // 8], i8, name="pa")
    proj = air.tensor([S, E], bf16, name="proj")
    res1 = air.tensor([S, E], bf16, name="res1")
    pn = air.tensor([S * E * 9 // 8], i8, name="pn")
    ps = air.tensor([S // 64, H // 64, PS], bf16, name="ps")
    down = air.tensor([S, E], bf16, name="down")
    out = air.tensor([S * E], bf16, name="out")

    def a_rows(P, cfg):
        Pv = P.reshape(cfg.M // cfg.tm, cfg.kt, cfg.a_strip)
        return lambda r: Pv[r : r + 1, :, :]

    def add(a, b, dst, out_2d, name):
        n = S * E
        _emit_add(
            a,
            b,
            dst,
            n,
            E,
            n // 8,
            bf16,
            16,
            8,
            1,
            out_2d,
            name + "_seg",
            name + "_herd",
        )

    with air.launch(name="o_ffn") as launch:

        @launch.body
        def _():
            emit_pack(attn, pa, S, E, pack)

        @launch.body
        def _():
            bg.emit(
                o,
                pa,
                wo,
                proj,
                k_mm,
                crow=True,
                prefix="o",
                acc_len=ACC,
                a_row=a_rows(pa, o),
            )

        @launch.body
        def _():
            add(proj, x, res1, True, "radd")

        @launch.body
        def _():
            emit_rmsp(res1, ffn_norm, pn, S, E, rmsp)

        def gate_up(h):
            # N tile (g, x) of half h is SwiGLU column tile h * H / 128 + g * hn + x of ps
            off = h * H // 128

            def c_pass(g, xx, r):
                t = off + g * gu.hn + xx
                return ps[r * gu.hm : (r + 1) * gu.hm, t : t + 1, :]

            def body():
                bg.emit(
                    gu,
                    pn,
                    wgu[h],
                    ps,
                    k_mm,
                    prefix=f"gu{h}",
                    acc_len=ACC,
                    a_row=a_rows(pn, gu),
                    c_pass=c_pass,
                    epi=swiglu,
                    c_out=PS,
                )

            return body

        for h in range(2):
            launch.body(gate_up(h))

        @launch.body
        def _():
            # a 128-row A strip's K step = the two 64-row strips' K steps of ps back to back
            pv = ps.reshape(S // 128, 2, H // 64, PS)
            bg.emit(
                d,
                ps,
                wd,
                down,
                k_dn,
                crow=True,
                prefix="dn",
                acc_len=ACC,
                a_row=lambda r: pv[r : r + 1, :, :, :].transpose(0, 2, 1, 3),
            )

        @launch.body
        def _():
            add(down, res1, out, False, "fadd")

    return launch.build(target="npu2")


def pack_weights(sh, wo, w_gate, w_up, w_down):
    """Host packing, once per layer: wo [E][E], w_gate / w_up [E][H], w_down [H][E] (x @ W orientation) -> the
    GEMMs' packed B operands (int8 views): wo, wgu0, wgu1 (gate and up columns interleaved per 64, half of H each),
    wd."""
    f32 = lambda w: np.asarray(w, dtype=np.float32)
    E, H = sh.E, sh.H
    g, u = f32(w_gate), f32(w_up)
    wgu = []
    for h in range(2):
        cols = slice(h * H // 2, (h + 1) * H // 2)
        gi = g[:, cols].reshape(E, H // 128, 1, 64)
        ui = u[:, cols].reshape(E, H // 128, 1, 64)
        wgu.append(
            bg.pack_b(sh.gu, np.concatenate([gi, ui], axis=2).reshape(E, H))
            .view(np.int8)
            .reshape(sh.gu.gn, sh.gu.hn, -1)
        )
    return (
        bg.pack_b(sh.o, f32(wo)).view(np.int8).reshape(sh.o.gn, sh.o.hn, -1),
        wgu[0],
        wgu[1],
        bg.pack_b(sh.d, f32(w_down)).view(np.int8).reshape(sh.d.gn, sh.d.hn, -1),
    )
