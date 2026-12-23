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

Args, in order: attn, wo, x, ffn_norm, wgu0, wgu1, wd (inputs), pa, proj, res1, pn, ps, down, out; with packed_attn
the packed attention output pa first, no attn: pa, wo, x, ffn_norm, wgu0, wgu1, wd, proj, res1, pn, ps, down, out.
"""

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

from air_examples.llms.shared.builders.bfp16_parts import (  # noqa: E402
    ACC,
    PS,
    emit_pack,
    emit_rmsp,
    kernel_objects,  # noqa: F401 (the callers build the objects through this module)
)


class Shapes:
    """The four GEMMs of a layer with sequence S, embedding E and FFN hidden size H."""

    def __init__(self, seq, emb, hidden):
        self.S, self.E, self.H = seq, emb, hidden
        assert seq % 512 == 0 and emb % 1024 == 0 and hidden % 2048 == 0
        self.o = bg.Config(seq, emb, emb, tm=64, tn=128, nch=3)
        # each gate|up GEMM covers half of H: its N = H / 2 gate + H / 2 up columns, interleaved per 64
        self.gu = bg.Config(seq, emb, hidden, tm=64, tn=128, nch=2)
        self.d = bg.Config(seq, hidden, emb, tm=128, tn=64, order="s")


def build_o_ffn_bfp16(seq=2048, emb=2048, hidden=8192, packed_attn=False):
    """The kernel (an air.api launch of 8 bodies) as an MLIR module; its objects come from kernel_objects(emb).
    packed_attn: the attention output arrives packed (flash_attn_bfp16's pa, the first argument); no pack launch.
    """
    sh = Shapes(seq, emb, hidden)
    S, E, H = seq, emb, hidden
    o, gu, d = sh.o, sh.gu, sh.d
    hl = bg.helpers("bfp16_gemm_helpers.o")
    k_mm = bg.kernels("gemm_64x128.o", "gemm_64x128", hl)
    k_dn = bg.kernels("gemm_128x64.o", "gemm_128x64", hl)
    pack = air.extern("pack_a16", link_with="pack_a.o", scalars=[i32])
    rmsp = air.extern("rmsp8", link_with=f"rmsp_{emb}.o")
    swiglu = air.extern("swiglu_pack_c", link_with="swiglu_pack.o")

    if packed_attn:
        pa = air.tensor([S * E * 9 // 8], i8, name="pa")
    else:
        attn = air.tensor([S, E], bf16, name="attn")
    wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    x = air.tensor([S, E], bf16, name="x")
    ffn_norm = air.tensor([E], bf16, name="ffn_norm")
    wgu = [
        air.tensor([gu.gn, gu.hn, gu.kt * gu.b_tile], i8, name=f"wgu{h}")
        for h in range(2)
    ]
    wd = air.tensor([d.gn, d.hn, d.kt * d.b_tile], i8, name="wd")
    if not packed_attn:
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

        if not packed_attn:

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
