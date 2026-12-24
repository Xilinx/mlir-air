# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pieces of the bfp16 llama-style layer kernels (o_ffn_bfp16, qkv_bfp16): the kernel objects and the emitters of
one launch body each -- activations packed as the GEMMs' bfp16 A, fused RMSNorm + pack, RoPE writing flash
attention's packed operands.

Packed bfp16 operands are blocks of 8 values sharing an exponent (72 B per 8 x 8 tile); a 64 x 64 A strip or B
operand is 4608 B, [m2 4][k1 8][m1 2] tiles (A) as the generated GEMM kernels read them.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32, i8, i32

from air_examples.matrix_multiplication.bfp16_generated_asm import gemm as bg

KERNELS = Path(__file__).resolve().parents[1] / "kernels_bfp16"
GEMM_DIR = Path(bg.__file__).resolve().parent

STRIP = 4608  # bytes of one 64 x 64 packed bfp16 operand
PS = (
    STRIP // 2
)  # the same as 16-bit slots (operands written by kernels through bf16 buffers)


def rmsp_fits(emb):
    """Whether emit_rmsp's core buffers fit L1: the norm weights, 8 bf16 rows, their packed bfp16, the f32 sums of
    squares and the encoding's staging (29 B per column and 1 KB)."""
    return emb * 2 + emb * 2 + 8 * emb * 2 + emb // 64 * 8 * 72 + 1024 <= bg.L1_BYTES


def kernel_objects(emb):
    """The objects the kernel links, built in the current directory: the generated microkernels for the two tiles,
    the pack, fused RMSNorm + pack and SwiGLU epilogue kernels."""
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
    fa_kernel_object()


def fa_kernel_object():
    """fa_bfp16.o in the current directory: flash attention's generated assembly functions -- the 64 x 64 x 64
    bfp16 GEMMs (C = A B^T and C += A B^T, gemm_gen.py) and the softmax / rescale / merge / zero / cascade sweeps
    (sm_gen.py). The generators place each kernel's loop on a 16-byte boundary in two passes (a size probe, then
    the padded kernel).
    """
    if Path("fa_bfp16.o").exists():
        return
    peano = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin")
    gen = KERNELS / "fa_gen"
    py = lambda *a, **kw: subprocess.check_call(  # noqa: E731
        [sys.executable, *map(str, a)], stdout=subprocess.DEVNULL, **kw
    )
    asm = lambda s, o: subprocess.check_call(  # noqa: E731
        [
            os.path.join(peano, "clang"),
            "--target=aie2p-none-unknown-elf",
            "-c",
            s,
            "-o",
            o,
        ]
    )

    def sym(obj, name):
        out = subprocess.run(
            [os.path.join(peano, "llvm-nm"), obj], capture_output=True, text=True
        ).stdout
        return next(
            int(f.split()[0], 16) for f in out.splitlines() if f.endswith(" " + name)
        )

    for name, extra in (("fa2_gemm_impl_z", ["--cz"]), ("fa2_gemm_impl", [])):
        ga = ["--mode", "pipe", "--m2", "4", "--n2", "4", "--k1", "8", *extra]
        py(gen / "gemm_gen.py", *ga, "--pad", "0", "--asm", "pro.s", "--pro-only")
        asm("pro.s", "pro.o")
        pad = -sym("pro.o", "proend") % 16
        py(gen / "gemm_gen.py", *ga, "--pad", pad, "--asm", "p2.s")
        asm("p2.s", "p2.o")
        endpad = -sym("p2.o", "asmend") % 16
        py(
            gen / "gemm_gen.py",
            *ga,
            "--sim",
            "--pad",
            pad,
            "--endpad",
            endpad,
            "--obj-asm",
            f"{name}.s",
            "--name",
            name,
        )
        asm(f"{name}.s", f"{name}.o")
    py(gen / "sm_mk.py", Path("smgen").resolve())
    asm("smgen/sm.s", "fa_sm.o")
    subprocess.check_call(
        [
            os.path.join(peano, "ld.lld"),
            "-r",
            "fa2_gemm_impl_z.o",
            "fa2_gemm_impl.o",
            "fa_sm.o",
            "-o",
            "fa_bfp16.o",
        ]
    )


def externs(emb=2048):
    """Every kernel the bfp16 layer kernels call, declared once per module (a declaration belongs to the module it
    is made in): the GEMM microkernels and flash attention's generated functions (fa_bfp16.o).
    """
    from types import SimpleNamespace

    def fa(name):
        # none of these kernels acquires a lock: control-packet teardown can drain its callers' locks
        return air.extern(name, link_with="fa_bfp16.o", no_lock_acquires=True)

    return SimpleNamespace(
        mm=bg.kernels("gemm_64x128.o", "gemm_64x128"),
        dn=bg.kernels("gemm_128x64.o", "gemm_128x64"),
        fa=SimpleNamespace(
            qk=fa("fa2_gemm_impl_z"),  # C = A B^T
            pv=fa("fa2_gemm_impl"),  # C += A B^T
            smax=fa("fa2_smax_asm"),
            smp=fa("fa2_smp_asm"),
            resc=fa("fa2_resc_asm"),
            merge=fa("fa2_merge_asm"),
            zero_gp=fa("fa2_zero8k_asm"),
            casc_put=fa("fa2_cput_asm"),
            casc_get=fa("fa2_cget_asm"),
            init=fa("fa2_init_asm"),
            mask=fa("fa2_mask_asm"),
        ),
    )


def swiglu_epilogue(acc):
    """The gate|up GEMM's epilogue on its core's f32 C tile `acc` (64 x 128 as bytes, the generated kernel's layout
    [m1 2][m2 4][n2 8][n1 2][m0 8][n0 8]; columns 0..63 gate, 64..127 up): SiLU(gate) * up as the down GEMM's packed
    bfp16 A strip, [m2][k1][m1] blocks of 72 B at the start of acc. SiLU(g) = g * 0.5 * (1 + tanh(g / 2)) in bf16,
    the product with up in f32, written over the gate tiles; then each (m2, n2)'s four tiles are packed. Their
    blocks land below every gate tile packed after them."""
    for i in range(8):  # (m1, m2): its 512 gate values, then its 512 up values
        gv = acc.view_as(f32, [512], at=i * 4096, vector=64)
        uv = acc.view_as(f32, [512], at=i * 4096 + 2048, vector=64)
        g = ops.cast(gv[:], bf16)
        t = ops.cast(ops.tanh(ops.cast(g, f32) * 0.5), bf16)
        sil = ops.cast(g * (t + 1.0), bf16)
        gv[:] = ops.cast(sil, f32) * ops.cast(ops.cast(uv[:], bf16) * 0.5, f32)
    tiles = acc.view_as(
        f32, [2, 4, 8, 2, 8, 8]
    )  # [m1][m2][n2][n1][m0][n0], gate at n2 < 4
    blocks = acc.view_as(bfp16ebs8, [4, 4, 2, 2])  # [m2][n2][n1][m1]
    stage = air.alloc([4 * 64], f32, scope=acc.scope)
    for m2 in air.sequential(4):
        for n2 in air.sequential(4):
            ops.encode_bfp16(
                tiles[:, m2 : m2 + 1, n2 : n2 + 1, :, :, :].transpose(1, 2, 3, 0, 4, 5),
                blocks[m2 : m2 + 1, n2 : n2 + 1, :, :],
                staging=stage,
            )


def emit_pack(A, P, M, K, kc=256, prefix="pk"):
    """P = packed bfp16 A of the bf16 [M][K] A (the GEMM's [M/64][K/64][4 x 1152 B] layout). Column x takes the
    64-row tile j * 8 + x, kc columns at a time; core y packs its 16 rows into 1152 B per K tile.
    """
    assert M % 512 == 0 and K % kc == 0 and kc % 64 == 0
    KT, nkt, S = K // 64, kc // 64, 1152
    inl3, outl3 = air.channel(prefix + "InL3", size=[8]), air.channel(
        prefix + "OutL3", size=[8]
    )
    toc = air.channel(prefix + "ToCore", size=[8, 4])
    fromc = air.channel(prefix + "FromCore", size=[8, 4])
    with air.segment(name=prefix + "_seg") as seg:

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
            with air.herd(
                [range(8), range(4)], name=prefix + "_herd", shape=(8, 4)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    stage = air.alloc([16 * 64], bf16, scope=p)
                    for j in air.sequential(M // 512):
                        for c in air.sequential(K // kc):
                            t_in = air.alloc([16, kc], bf16, scope=p)
                            t_out = air.alloc([nkt * S], i8, scope=p)
                            toc.get(t_in, indices=[tx, ty])
                            # tiles in [kt][k1][m1] order, a tile's rows m0 and columns k0 from row m1 * 8 + m0
                            tiles = t_in.reshape(2, 8, nkt, 8, 8).transpose(
                                2, 3, 0, 1, 4
                            )
                            blocks = t_out.view_as(bfp16ebs8, [nkt, 8, 2])
                            for kt in air.sequential(nkt):
                                ops.encode_bfp16(
                                    tiles[kt : kt + 1, :, :, :, :],
                                    blocks[kt : kt + 1, :, :],
                                    staging=stage,
                                )
                            fromc.put(t_out, indices=[tx, ty])


def emit_rmsp(X, W, P, M, K, prefix="rp", l3_type=None):
    """P = packed bfp16 of RMSNorm(X) * W for a bf16 [M][K] X: the mean square in f32, then bf16(bf16(x * rstd) * w)
    with rstd = bf16(1 / sqrt(ms + eps)), as the weighted_rms_norm example. Column x takes the 64-row tile j * 8 + x
    in two halves h; core y gets the 8 rows y * 16 + h * 8 .. (its A rows m2 = y, m1 = h) and packs them in [kt][k1]
    order, and the memtile scatters its 72 B slots into the A layout.
    """
    KT, S = K // 64, 72
    ct = {"channel_type": l3_type} if l3_type else {}
    inl3 = air.channel(prefix + "InL3", size=[8], **ct)
    outl3 = air.channel(prefix + "OutL3", size=[8])
    wl3 = air.channel(prefix + "WL3", size=[8], **ct)
    toc, fromc = air.channel(prefix + "ToCore", size=[8, 4]), air.channel(
        prefix + "FromCore", size=[8, 4]
    )
    wtoc = air.channel(prefix + "WToCore", size=[8, 1], broadcast_shape=[8, 4])
    # rows of a 64-row tile in (h, y, r) order: row y * 16 + h * 8 + r
    Xv = X.reshape(M // 64, 4, 2, 8, K)
    with air.segment(name=prefix + "_seg") as seg:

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
            with air.herd(
                [range(8), range(4)], name=prefix + "_herd", shape=(8, 4)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    w1 = air.alloc([K], bf16, scope=p, vector=32)
                    wtoc.get(w1, indices=[tx, ty])
                    sq = air.alloc([K // 2], f32, scope=p, vector=16)
                    ms = air.alloc([1], f32, scope=p)
                    rstd = air.alloc([1], bf16, scope=p)
                    stage = air.alloc([8 * 64], bf16, scope=p)
                    for j in air.sequential(M // 512):
                        for hh in air.sequential(2):
                            t_in = air.alloc([8 * K * 2], i8, scope=p)
                            t_out = air.alloc([KT * 8 * S], i8, scope=p)
                            toc.get(t_in, indices=[tx, ty])
                            x = t_in.view_as(bf16, [8, K], vector=32)
                            for r in air.sequential(8):
                                # sum of squares: the two halves of the row, then halving down to 64 partial sums
                                lo = ops.cast(x[r, 0 : K // 2], f32)
                                hi = ops.cast(x[r, K // 2 : K], f32)
                                sq[:] = lo * lo + hi * hi
                                n = K // 4
                                while n >= 64:
                                    sq[0:n] = sq[0:n] + sq[n : 2 * n]
                                    n //= 2
                                ms[:] = ops.reduce_add(sq[0:64])
                                rstd[:] = ops.cast(
                                    ops.rsqrt(ms[:] * (1.0 / K) + 1e-5), bf16
                                )
                                x[r, :] = x[r, :] * rstd[:] * w1[:]
                            rows = t_in.view_as(bf16, [8, KT * 8, 8])
                            blocks = t_out.view_as(bfp16ebs8, [KT * 8])
                            for kt in air.sequential(KT):
                                ops.encode_bfp16(
                                    rows[:, kt * 8 : kt * 8 + 8, :].transpose(1, 0, 2),
                                    blocks[kt * 8 : kt * 8 + 8],
                                    staging=stage,
                                )
                            fromc.put(t_out, indices=[tx, ty])


def emit_rope(QKV, LUT, out, pk, S, heads, hd, col_off, kind, herd_x=8):
    """RoPE of `heads` heads of width hd at columns col_off.. of the row-major [S][nqkv] QKV, one 64-row block of one
    head per core step (the LUT rows, [cos | sin] per position, are the same for every head), as the llms/ half-split
    RoPE: [x1 c - x2 s | x1 s + x2 c] in f32, rounded once to bf16. Then the generated GEMM's packed operands of
    flash attention, 64 x 64 bf16 -> 64 blocks of 72 B:
      "q": pk = rotated Q x log2e / 8 (scaled in f32) as the A operand, [head][q block][PS]: block (mi, k1, m1) is
           rows (m1 * 4 + mi) * 8 .. + 8, columns k1 * 8 .. + 8;
      "k": out = rotated K (bf16 [head][block][K | V][64][hd], kv_part 0), pk = it as the B operand of S = Q K^T
           ([head][block][K | V^T][PS]): block (ri, k1, r1) is keys ri * 16 + r1 * 8 .. + 8, columns k1 * 8 .. + 8;
      "v": no rotation, out = V (kv_part 1), pk = V^T as the B operand of O = P V: block (ri, k1, r1) is the
           columns ri * 16 + r1 * 8 .. + 8 of keys k1 * 8 .. + 8, transposed."""
    assert hd == 64 and S % (herd_x * 64) == 0
    spt, nblk = S // herd_x, S // 64
    lut = LUT.reshape(S, heads, hd) if LUT is not None else None
    pk4 = pk.reshape(heads, nblk, 2 if kind != "q" else 1, STRIP)
    out5 = out.reshape(heads, nblk, 2, 64, hd) if out is not None else None
    from ml_dtypes import bfloat16

    log2e_8 = float(bfloat16(1.4426950408889634 / 8))  # the scale as a bf16 value
    with air.segment(name=f"rope{kind}_seg") as seg:

        @seg.body
        def _():
            with air.herd(
                [range(herd_x), range(1)], name=f"rope{kind}_herd", shape=(herd_x, 1)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    l1_in = air.alloc([64, hd], bf16, scope=p, vector=32)
                    l1_lut = (
                        air.alloc([64, hd], bf16, scope=p, vector=32)
                        if kind != "v"
                        else None
                    )
                    # not l1_in: its input and output DMAs would race
                    l1_out = (
                        air.alloc([64, hd], bf16, scope=p, vector=32)
                        if kind != "q"
                        else None
                    )
                    l1_pk = air.alloc([STRIP], i8, scope=p)
                    blocks = l1_pk.view_as(bfp16ebs8, [4, 8, 2])
                    if kind == "q":
                        qs = air.alloc([64, hd], f32, scope=p, vector=32)
                        stage = air.alloc([16 * 64], f32, scope=p)
                    else:
                        stage = air.alloc([16 * 64], bf16, scope=p)
                    for lb in air.sequential(0, spt // 64):
                        s0 = lb * 64 + tx * spt
                        blk = lb + tx * (spt // 64)
                        if kind != "v":
                            ops.load(l1_lut, lut[s0 : s0 + 64, 0:1, :])
                        for hh in air.sequential(0, heads):
                            c0 = col_off + hh * hd
                            ops.load(l1_in, QKV[s0 : s0 + 64, c0 : c0 + hd])
                            if kind == "v":
                                l1_out[:] = l1_in[:]
                                # [k1][i][ri][r1][j] -> tiles (ri, k1, r1), each transposed
                                tiles = l1_in.reshape(8, 8, 4, 2, 8).transpose(
                                    2, 0, 3, 1, 4
                                )
                                tr = True
                            else:
                                x1, x2 = ops.cast(l1_in[:, 0:32], f32), ops.cast(
                                    l1_in[:, 32:64], f32
                                )
                                c, sn = ops.cast(l1_lut[:, 0:32], f32), ops.cast(
                                    l1_lut[:, 32:64], f32
                                )
                                lo, hi = x1 * c - x2 * sn, x1 * sn + x2 * c
                                tr = False
                                if kind == "q":
                                    qs[:, 0:32] = (
                                        ops.cast(ops.cast(lo, bf16), f32) * log2e_8
                                    )
                                    qs[:, 32:64] = (
                                        ops.cast(ops.cast(hi, bf16), f32) * log2e_8
                                    )
                                    # [m1][mi][r][k1][j] -> tiles (mi, k1, m1)
                                    tiles = qs.reshape(2, 4, 8, 8, 8).transpose(
                                        1, 3, 0, 2, 4
                                    )
                                else:
                                    l1_out[:, 0:32] = ops.cast(lo, bf16)
                                    l1_out[:, 32:64] = ops.cast(hi, bf16)
                                    # [ri][r1][i][k1][j] -> tiles (ri, k1, r1)
                                    tiles = l1_out.reshape(4, 2, 8, 8, 8).transpose(
                                        0, 3, 1, 2, 4
                                    )
                            for ri in air.sequential(4):
                                ops.encode_bfp16(
                                    tiles[ri : ri + 1, :, :, :, :],
                                    blocks[ri : ri + 1, :, :],
                                    staging=stage,
                                    transpose=tr,
                                )
                            if kind == "q":
                                ops.store(l1_pk, pk4[hh : hh + 1, blk : blk + 1, :, :])
                                continue
                            pp = int(kind == "v")
                            ops.store(
                                l1_out,
                                out5[hh : hh + 1, blk : blk + 1, pp : pp + 1, :, :],
                            )
                            ops.store(
                                l1_pk, pk4[hh : hh + 1, blk : blk + 1, pp : pp + 1, :]
                            )
