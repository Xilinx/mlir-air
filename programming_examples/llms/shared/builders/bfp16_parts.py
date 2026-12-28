# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pieces of the bfp16 llama-style layer kernels (o_ffn_bfp16, qkv_bfp16): the kernel objects and the emitters of
one launch body each -- activations packed as the GEMMs' bfp16 A, fused RMSNorm + pack, RoPE writing flash
attention's packed operands, the gate|up GEMM's SwiGLU epilogue.

Packed bfp16 operands are blocks of 8 values sharing an exponent (72 B per 8 x 8 tile); a 64 x 64 A strip or B
operand is 4608 B, [m2 4][k1 8][m1 2] tiles (A) as the generated GEMM kernels read them.
"""

import functools
import math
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


def rmsp_fits(emb, layer_norm=False):
    """Whether emit_rmsp keeps a core's 8 rows whole in L1: the norm weights (and a LayerNorm's bias), 8 bf16 rows,
    their packed bfp16, the f32 sums of squares and the encoding's staging (29 B per column and 1 KB). Otherwise it
    takes them in chunks.
    """
    w = emb * 2 * (1 + layer_norm)
    return w + emb * 2 + 8 * emb * 2 + emb // 64 * 8 * 72 + 1024 <= bg.L1_BYTES


def rmsp_supports(emb):
    """Whether emit_rmsp handles an embedding of emb: whole rows, or chunks of emb / 4 columns
    (_emit_rmsp_chunked)."""
    if rmsp_fits(emb):
        return True
    # a column's memtile: half a tile of rows, their packed output and the norm weights
    return (
        emb % 256 == 0
        and 32 * emb * 2 + emb // 64 * 4608 // 2 + emb * 2 <= bg.MEMTILE_BYTES
    )


def fitting(config, options):
    """config(o) for the first of options it accepts (a bg.Config that fits L1 and the memtile)."""
    for o in options:
        try:
            return config(o)
        except AssertionError:
            continue
    raise AssertionError(f"no GEMM configuration of {options} fits")


def gemm_name(tm, tn, tag="", tk=64):
    """The symbol (and object stem) of the generated GEMM microkernel for C tile tm x tn and K step tk."""
    return f"gemm_{tm}x{tn}{tag}" + (f"_k{tk}" if tk != 64 else "")


def kernel_objects(emb, tiles=((64, 128), (128, 64)), q4k=False):
    """The objects the kernels link, built in the current directory: the generated GEMM microkernels for the C
    tiles (tm, tn), (tm, tn, tag) (a second symbol of the same tile, for a call with another A type) or
    (tm, tn, tag, tk) (K step tk), flash attention's and the SwiGLU epilogues' generated functions, and with q4k
    fused_prefill's Q4_K dequantization (dq4k.o).
    """
    if q4k:
        dq4k_object()
    for tile in sorted(set(tiles) | {(64, 128), (128, 64)}):
        tm, tn = tile[:2]
        tk = tile[3] if len(tile) > 3 else 64
        name = gemm_name(*tile)
        if Path(f"{name}.o").exists():
            continue
        subprocess.check_call(
            [
                sys.executable,
                str(GEMM_DIR / "gen" / "g2.py"),
                "--m",
                str(tm),
                "--k",
                str(tk),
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


def dq4k_object():
    """dq4k.o in the current directory: fused_prefill's gemm_bfp16.cc built for its Q4_K B tiles (64 columns x
    128 K), whose dq4k_bfp16 dequantizes a K step's two Q4_K packets into a bfp16 B tile.
    """
    if Path("dq4k.o").exists():
        return
    from air_examples.llms.shared.fused_prefill import build as fb

    subprocess.check_call(
        [
            fb._peano(),
            *fb._flags(),
            "-c",
            str(
                Path(__file__).resolve().parents[1]
                / "fused_prefill/kernels/gemm_bfp16.cc"
            ),
            "-o",
            "dq4k.o",
            "-DDIM_M=64",
            "-DDIM_N=64",
            "-DDIM_K=128",
            "-DGEMM_Q4K",
        ]
    )


def fa_kernel_object():
    """fa_bfp16.o in the current directory: flash attention's generated assembly functions -- the 64 x 64 x 64
    bfp16 GEMMs (C = A B^T and C += A B^T, gemm_gen.py) and the softmax / rescale / merge / zero / cascade sweeps
    (sm_gen.py). The generators place each kernel's loop on a 16-byte boundary in two passes (a size probe, then
    the padded kernel).
    """
    if all(
        Path(o).exists() for o in ("fa_bfp16.o", "fa_qk128.o", "geglu.o", "swiglu32.o")
    ):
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

    # (name, k1, C = A B^T): the 64 x 64 x 64 GEMMs, and S = Q K^T over head dim 128 (its own object, so that
    # head-dim-64 kernels do not carry it)
    for name, k1, extra in (
        ("fa2_gemm_impl_z", 8, ["--cz"]),
        ("fa2_gemm_impl", 8, []),
        ("fa2_qk128_z", 16, ["--cz"]),
    ):
        ga = ["--mode", "pipe", "--m2", "4", "--n2", "4", "--k1", str(k1), *extra]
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
    asm("smgen/swiglu.s", "swiglu.o")
    asm("smgen/swiglu32.s", "swiglu32.o")
    asm("smgen/geglu.s", "geglu.o")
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
    os.replace("fa2_qk128_z.o", "fa_qk128.o")


def externs(emb=2048):
    """Every kernel the bfp16 layer kernels call, declared once per module (a declaration belongs to the module it
    is made in): the GEMM microkernels and flash attention's generated functions (fa_bfp16.o).
    """
    from types import SimpleNamespace

    def fa(name):
        # none of these kernels acquires a lock: control-packet teardown can drain its callers' locks
        return air.extern(name, link_with="fa_bfp16.o", no_lock_acquires=True)

    return SimpleNamespace(
        swiglu=air.extern(
            "swiglu_asm", link_with="swiglu.o", scalars=[i32], no_lock_acquires=True
        ),
        geglu=air.extern(
            "geglu_asm", link_with="geglu.o", scalars=[i32], no_lock_acquires=True
        ),
        swiglu32=air.extern(
            "swiglu32_asm", link_with="swiglu32.o", scalars=[i32], no_lock_acquires=True
        ),
        # dq4k_bfp16 of a K step's two Q4_K packets in one buffer
        dq4k=air.extern("dq4k2_bfp16", link_with="dq4k.o", no_lock_acquires=True),
        mm=bg.kernels("gemm_64x128.o", "gemm_64x128"),
        dn=bg.kernels("gemm_128x64.o", "gemm_128x64"),
        # the microkernel of any other C tile (kernel_objects builds it), declared once per tile
        gemm=functools.cache(
            lambda tm, tn, tag="", tk=64: bg.kernels(
                gemm_name(tm, tn, tag, tk) + ".o", gemm_name(tm, tn, tag, tk)
            )
        ),
        fa=SimpleNamespace(
            qk=fa("fa2_gemm_impl_z"),  # C = A B^T
            qk128=air.extern(  # S = Q K^T over head dim 128
                "fa2_qk128_z", link_with="fa_qk128.o", no_lock_acquires=True
            ),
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
            pk=fa("fa2_pk_asm"),
        ),
    )


def swiglu_epilogue(swiglu):
    """The gate|up GEMM's epilogue on its core's f32 C tile (64 x 128 as bytes; columns 0..63 gate, 64..127 up):
    act(gate) * up as the down GEMM's packed bfp16 A strip at the start of the tile, by the generated swiglu (SiLU)
    or geglu (GELU, tanh form; sm_gen.py) passed in, one row group at a time."""

    def epi(acc):
        for m2 in air.sequential(4):
            swiglu(acc, m2)

    return epi


def swiglu32_epilogue(swiglu32):
    """swiglu_epilogue for a 64 x 64 up|gate C tile (columns 0..31 up, 32..63 gate): SiLU(gate) * up, 64 x 32, as
    half of each row group's blocks of the down GEMM's packed bfp16 A ([m2 4][576 B] at the start of the tile).
    """

    def epi(acc):
        for m2 in air.sequential(4):
            swiglu32(acc, m2)

    return epi


def emit_pack(A, P, M, K, kc=256, prefix="pk", bias=None, gelu=False):
    """P = packed bfp16 A of the bf16 [M][K] A (the GEMM's [M/64][K/64][4 x 1152 B] layout). Column x takes the
    64-row tile j * 8 + x, kc columns at a time; core y packs its 16 rows into 1152 B per K tile. bias (bf16 [K]) is
    added to every row first, then with gelu the tanh-approximate GELU (air.api ops.gelu) applied.
    """
    assert M % 512 == 0 and K % kc == 0 and kc % 64 == 0
    KT, nkt, S = K // 64, kc // 64, 1152
    inl3, outl3 = air.channel(prefix + "InL3", size=[8]), air.channel(
        prefix + "OutL3", size=[8]
    )
    toc = air.channel(prefix + "ToCore", size=[8, 4])
    fromc = air.channel(prefix + "FromCore", size=[8, 4])
    if bias is not None:
        bl3 = air.channel(prefix + "BL3", size=[8])
        btoc = air.channel(prefix + "BToCore", size=[8, 1], broadcast_shape=[8, 4])
    with air.segment(name=prefix + "_seg") as seg:

        @seg.body
        def _():
            l2in = [
                air.alloc([64, kc], bf16, scope=seg.private(), column=x)
                for x in range(8)
            ]
            if bias is not None:
                l2b = [
                    air.alloc([K], bf16, scope=seg.private(), column=x)
                    for x in range(8)
                ]
                for x in range(8):
                    bl3.put(bias, indices=[x])
                for x in range(8):
                    bl3.get(l2b[x], indices=[x])
                    btoc.put(l2b[x], indices=[x, 0])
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
                    if bias is not None:
                        b1 = air.alloc([K], bf16, scope=p, vector=32)
                        btoc.get(b1, indices=[tx, ty])
                    for j in air.sequential(M // 512):
                        for c in air.sequential(K // kc):
                            t_in = air.alloc([16, kc], bf16, scope=p, vector=32)
                            t_out = air.alloc([nkt * S], i8, scope=p)
                            toc.get(t_in, indices=[tx, ty])
                            if bias is not None or gelu:
                                for r in air.sequential(16):
                                    v = t_in[r, :]
                                    if bias is not None:
                                        v = v + b1[c * kc : c * kc + kc]
                                    t_in[r, :] = ops.gelu(v) if gelu else v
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


def _emit_sum_squares(rows, r, sq, ms, K, square=True):
    """ms = the f32 sum of squares of row r of the bf16 rows ([n][K]) (with square False, the sum): the squares of
    its two halves added into sq, then sq folded in half while each half stays a whole number of vectors and at
    least 64 wide, then reduced.
    """
    lo = ops.cast(rows[r, 0 : K // 2], f32)
    hi = ops.cast(rows[r, K // 2 : K], f32)
    sq[:] = lo * lo + hi * hi if square else lo + hi
    n = K // 2
    while n % 32 == 0 and n // 2 >= 64:
        n //= 2
        sq[0:n] = sq[0:n] + sq[n : 2 * n]
    ms[:] = ops.reduce_add(sq[0:n])


def emit_head_fix(X, Y, PRM, M, heads, hd, op, eps=1e-6, prefix="hf"):
    """Y (bf16 [M][heads * hd]) = the first heads * hd columns of the bf16 [M][*] X fixed up per head h of width hd,
    with PRM (bf16 [heads][hd]) holding one row per head: op "norm" is RMSNorm over the head's hd values with weight
    PRM[h] (qwen3's QK-norm; as emit_rmsp, bf16(bf16(x * rstd) * w) with rstd = bf16(1 / sqrt(ms + eps))), op "bias"
    adds PRM[h] (qwen2's QKV bias). Column x takes the 64-row tile j * 8 + x, hg heads at a time; core y gets its 16
    rows of them.
    """
    assert op in ("norm", "bias") and M % 512 == 0 and hd % 64 == 0
    hg = next(g for g in (4, 2, 1) if heads % g == 0)
    W = hg * hd
    inl3, outl3 = air.channel(prefix + "InL3", size=[8]), air.channel(
        prefix + "OutL3", size=[8]
    )
    pl3 = air.channel(prefix + "PL3", size=[8])
    toc = air.channel(prefix + "ToCore", size=[8, 4])
    fromc = air.channel(prefix + "FromCore", size=[8, 4])
    ptoc = air.channel(prefix + "PToCore", size=[8, 1], broadcast_shape=[8, 4])
    with air.segment(name=prefix + "_seg") as seg:

        @seg.body
        def _():
            # the cores' results land in a buffer of their own (as emit_pack's): a buffer the cores read and also
            # write back into goes to DDR before their writes (#2769)
            l2, l2o = (
                [
                    air.alloc([64, W], bf16, scope=seg.private(), column=x)
                    for x in range(8)
                ]
                for _ in range(2)
            )
            l2p = [
                air.alloc([heads * hd], bf16, scope=seg.private(), column=x)
                for x in range(8)
            ]
            # DDR side
            for x in range(8):
                pl3.put(PRM, indices=[x])
            for j in air.sequential(M // 512):
                for c in air.sequential(heads // hg):
                    for x in range(8):
                        r = (j * 8 + x) * 64
                        inl3.put(X[r : r + 64, c * W : c * W + W], indices=[x])
                    for x in range(8):
                        r = (j * 8 + x) * 64
                        outl3.get(Y[r : r + 64, c * W : c * W + W], indices=[x])
            # memtile side
            for x in range(8):
                pl3.get(l2p[x], indices=[x])
                ptoc.put(l2p[x], indices=[x, 0])
            for j in air.sequential(M // 512):
                for c in air.sequential(heads // hg):
                    for x in range(8):
                        inl3.get(l2[x], indices=[x])
                        for y in range(4):
                            toc.put(l2[x][y * 16 : (y + 1) * 16, :], indices=[x, y])
                        for y in range(4):
                            fromc.get(l2o[x][y * 16 : (y + 1) * 16, :], indices=[x, y])
                        outl3.put(l2o[x], indices=[x])
            with air.herd(
                [range(8), range(4)], name=prefix + "_herd", shape=(8, 4)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    prm = air.alloc([heads, hd], bf16, scope=p, vector=32)
                    ptoc.get(prm, indices=[tx, ty])
                    if op == "norm":
                        sq = air.alloc([hd // 2], f32, scope=p, vector=16)
                        ms = air.alloc([1], f32, scope=p)
                        rstd = air.alloc([1], bf16, scope=p)
                    for j in air.sequential(M // 512):
                        for c in air.sequential(heads // hg):
                            t = air.alloc([16 * W * 2], i8, scope=p)
                            toc.get(t, indices=[tx, ty])
                            x = t.view_as(bf16, [16 * hg, hd], vector=32)
                            for r in air.sequential(16):
                                for g in air.sequential(hg):
                                    i = r * hg + g
                                    if op == "bias":
                                        x[i, :] = x[i, :] + prm[c * hg + g, :]
                                        continue
                                    _emit_sum_squares(x, i, sq, ms, hd)
                                    rstd[:] = ops.cast(
                                        ops.rsqrt(ms[:] * (1.0 / hd) + eps), bf16
                                    )
                                    x[i, :] = x[i, :] * rstd[:] * prm[c * hg + g, :]
                            fromc.put(t, indices=[tx, ty])


def emit_row_norm(X, Y, W, M, c0, w, eps=1e-6, prefix="rn"):
    """Y[:, c0 : c0 + w] (bf16) = RMSNorm over the w columns X[:, c0 : c0 + w] of every row of the bf16 [M][*] X,
    with weight W[c0 : c0 + w] (as emit_rmsp, bf16(bf16(x * rstd) * w) with rstd = bf16(1 / sqrt(ms + eps))): a norm
    over a whole row segment, where emit_head_fix's is per head (OLMo2's QK-norm over all heads, its post-norms).
    Column x takes the 16-row tile j * 8 + x; core y gets 4 rows of it.
    """
    R = 16
    assert M % (8 * R) == 0 and w % 64 == 0
    inl3, outl3 = air.channel(prefix + "InL3", size=[8]), air.channel(
        prefix + "OutL3", size=[8]
    )
    pl3 = air.channel(prefix + "PL3", size=[8])
    toc = air.channel(prefix + "ToCore", size=[8, 4])
    fromc = air.channel(prefix + "FromCore", size=[8, 4])
    ptoc = air.channel(prefix + "PToCore", size=[8, 1], broadcast_shape=[8, 4])
    with air.segment(name=prefix + "_seg") as seg:

        @seg.body
        def _():
            # the cores' results land in a buffer of their own (as emit_head_fix's)
            l2, l2o = (
                [
                    air.alloc([R, w], bf16, scope=seg.private(), column=x)
                    for x in range(8)
                ]
                for _ in range(2)
            )
            l2p = [
                air.alloc([w], bf16, scope=seg.private(), column=x) for x in range(8)
            ]
            # DDR side
            for x in range(8):
                pl3.put(W[c0 : c0 + w], indices=[x])
            for j in air.sequential(M // (8 * R)):
                for x in range(8):
                    r = (j * 8 + x) * R
                    inl3.put(X[r : r + R, c0 : c0 + w], indices=[x])
                for x in range(8):
                    r = (j * 8 + x) * R
                    outl3.get(Y[r : r + R, c0 : c0 + w], indices=[x])
            # memtile side
            for x in range(8):
                pl3.get(l2p[x], indices=[x])
                ptoc.put(l2p[x], indices=[x, 0])
            for j in air.sequential(M // (8 * R)):
                for x in range(8):
                    inl3.get(l2[x], indices=[x])
                    for y in range(4):
                        toc.put(l2[x][y * 4 : (y + 1) * 4, :], indices=[x, y])
                    for y in range(4):
                        fromc.get(l2o[x][y * 4 : (y + 1) * 4, :], indices=[x, y])
                    outl3.put(l2o[x], indices=[x])
            with air.herd(
                [range(8), range(4)], name=prefix + "_herd", shape=(8, 4)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    wt = air.alloc([1, w], bf16, scope=p, vector=32)
                    ptoc.get(wt, indices=[tx, ty])
                    sq = air.alloc([w // 2], f32, scope=p, vector=16)
                    ms = air.alloc([1], f32, scope=p)
                    rstd = air.alloc([1], bf16, scope=p)
                    for j in air.sequential(M // (8 * R)):
                        t = air.alloc([4 * w * 2], i8, scope=p)
                        toc.get(t, indices=[tx, ty])
                        x = t.view_as(bf16, [4, w], vector=32)
                        for r in air.sequential(4):
                            _emit_sum_squares(x, r, sq, ms, w)
                            rstd[:] = ops.cast(ops.rsqrt(ms[:] * (1.0 / w) + eps), bf16)
                            x[r, :] = x[r, :] * rstd[:] * wt[0, :]
                        fromc.put(t, indices=[tx, ty])


def emit_rmsp(X, W, P, M, K, prefix="rp", l3_type=None, eps=1e-5, layer_norm=False):
    """P = packed bfp16 of RMSNorm(X) * W for a bf16 [M][K] X: the mean square in f32, then bf16(bf16(x * rstd) * w)
    with rstd = bf16(1 / sqrt(ms + eps)), as the weighted_rms_norm example. Column x takes the 64-row tile j * 8 + x
    in two halves h; core y gets the 8 rows y * 16 + h * 8 .. (its A rows m2 = y, m1 = h) and packs them in [kt][k1]
    order, and the memtile scatters its 72 B slots into the A layout. Rows too wide for a core's L1 go through
    _emit_rmsp_chunked. layer_norm: LayerNorm instead, W [2 K] its weight then its bias: x = bf16(x - mean) (the
    mean in f32), then bf16(bf16(x * rstd) * w) + b.
    """
    if not rmsp_fits(K, layer_norm):
        assert (
            rmsp_supports(K) and not layer_norm
        ), f"RMSNorm + pack: no layout for K = {K}"
        return _emit_rmsp_chunked(X, W, P, M, K, prefix, l3_type, eps)
    KW = 2 * K if layer_norm else K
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
                air.alloc([KW], bf16, scope=seg.private(), column=x) for x in range(8)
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
                    w1 = air.alloc([KW], bf16, scope=p, vector=32)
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
                                if layer_norm:
                                    _emit_sum_squares(x, r, sq, ms, K, square=False)
                                    x[r, :] = ops.cast(
                                        ops.cast(x[r, :], f32) - ms[:] * (1.0 / K), bf16
                                    )
                                _emit_sum_squares(x, r, sq, ms, K)
                                rstd[:] = ops.cast(
                                    ops.rsqrt(ms[:] * (1.0 / K) + eps), bf16
                                )
                                if layer_norm:
                                    x[r, :] = (
                                        x[r, :] * rstd[:] * w1[0:K] + w1[K : 2 * K]
                                    )
                                else:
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


def _emit_rmsp_chunked(X, W, P, M, K, prefix, l3_type, eps):
    """emit_rmsp for rows wider than a core's L1: the memtile holds one half (32 rows) of a column's tile and sends
    each core its 8 rows twice in NC transfers of 8 * K / NC values: first two whole rows each, for the sums of
    squares (added in emit_rmsp's order), then a K / NC column chunk of all 8 rows each, to scale and pack. A core
    receives both passes into one buffer in one loop (a core channel's loops over different buffers are not kept in
    program order). A half's packed rows go out before the next half comes in: they are its m1 slot of the A
    layout's [kt][m2][k1][m1] blocks, every other 72 B."""
    NC = 4  # transfers per pass: two rows each in the first
    KT, S, kc = K // 64, 72, K // NC
    KTC = kc // 64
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
                air.alloc([32, K], bf16, scope=seg.private(), column=x)
                for x in range(8)
            ]
            l2out = [
                air.alloc([KT, 4, 8, 1, S], i8, scope=seg.private(), column=x)
                for x in range(8)
            ]
            l2w = [
                air.alloc([K], bf16, scope=seg.private(), column=x) for x in range(8)
            ]
            # DDR side: one transfer in per tile, one out per half; the memtile takes a tile's input as its halves
            Pv = P.reshape(M // 64, KT, 32, 2, S)
            for x in range(8):
                wl3.put(W, indices=[x])
            for j in air.sequential(M // 512):
                for x in range(8):
                    t = j * 8 + x
                    inl3.put(
                        Xv[t : t + 1, :, :, :, :].transpose(0, 2, 1, 3, 4), indices=[x]
                    )
                for x in range(8):
                    t = j * 8 + x
                    for hh in air.sequential(2):
                        outl3.get(Pv[t : t + 1, :, :, hh : hh + 1, :], indices=[x])
            # memtile side. One loop over the halves: sibling loops of different transfers on one memtile channel
            # are not kept in program order.
            for x in range(8):
                wl3.get(l2w[x], indices=[x])
                wtoc.put(l2w[x], indices=[x, 0])
            for j in air.sequential(M // 512):
                for x in range(8):
                    for hh in air.sequential(2):
                        inl3.get(l2in[x], indices=[x])
                        for y in range(4):
                            rows = l2in[x][y * 8 : y * 8 + 8, :]
                            toc.put(rows, indices=[x, y])  # whole rows
                            for c in air.sequential(NC):
                                toc.put(
                                    l2in[x][y * 8 : y * 8 + 8, c * kc : c * kc + kc],
                                    indices=[x, y],
                                )
                        for y in range(4):
                            for c in air.sequential(NC):
                                fromc.get(
                                    l2out[x][c * KTC : c * KTC + KTC, y, :, :, :],
                                    indices=[x, y],
                                )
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
                    rstd = air.alloc([8], bf16, scope=p)
                    stage = air.alloc([8 * 64], bf16, scope=p)
                    for j in air.sequential(M // 512):
                        for hh in air.sequential(2):
                            for it in air.sequential(2 * NC):
                                t_in = air.alloc([8 * kc * 2], i8, scope=p)
                                t_out = air.alloc([KTC * 8 * S], i8, scope=p)
                                toc.get(t_in, indices=[tx, ty])
                                with ops.branch(it < NC) as first:
                                    # rows 2 it, 2 it + 1
                                    two = t_in.view_as(bf16, [2, K], vector=32)
                                    for rr in air.sequential(2):
                                        _emit_sum_squares(two, rr, sq, ms, K)
                                        rstd[it * 2 + rr : it * 2 + rr + 1] = ops.cast(
                                            ops.rsqrt(ms[:] * (1.0 / K) + eps), bf16
                                        )
                                with first.otherwise():
                                    c = it - NC
                                    x = t_in.view_as(bf16, [8, kc], vector=32)
                                    for r in air.sequential(8):
                                        x[r, :] = (
                                            x[r, :]
                                            * rstd[r : r + 1]
                                            * w1[c * kc : c * kc + kc]
                                        )
                                    rows = t_in.view_as(bf16, [8, KTC * 8, 8])
                                    blocks = t_out.view_as(bfp16ebs8, [KTC * 8])
                                    for kt in air.sequential(KTC):
                                        ops.encode_bfp16(
                                            rows[:, kt * 8 : kt * 8 + 8, :].transpose(
                                                1, 0, 2
                                            ),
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
           columns ri * 16 + r1 * 8 .. + 8 of keys k1 * 8 .. + 8, transposed.
    The DMAs move a block as 8 x 8 tiles in (row block, column block) order, so the core computes and converts
    whole tiles; x1's tile k1 pairs with x2's tile k1 + nb / 2. The stores put the blocks in the operands' orders.
    Head dim 128 (two 64-column halves per operand, k1 to 16 for Q and K) goes through the core in two 32-row
    steps, whose results the memtile scatters into place: a whole 64 x 128 block does not fit L1.
    """
    assert hd in (64, 128) and S % (herd_x * 64) == 0 and heads % 2 == 0
    spt, nblk, X = S // herd_x, S // 64, herd_x
    nb, HB = hd // 8, hd // 64  # 8-column blocks of a head; its 64-column halves
    PSZ = HB * STRIP  # one packed 64-row block of a head
    # A DDR read takes the 64-row blocks of a group of hg heads (rows of hg * hd values, not hd); a column holds two
    # groups, so the next one arrives while its core works on this one.
    hg = math.gcd(heads // 2, 8 // HB)
    RH = HB  # row steps per block
    rr = 8 // RH  # 8-row blocks per step
    lut = LUT.reshape(S, heads, hd) if LUT is not None else None
    pk4 = pk.reshape(heads, nblk, 2 if kind != "q" else 1, PSZ)
    out4 = out.reshape(heads, nblk, 2, 64 * hd) if out is not None else None

    def tiles(b, j=0, n=1):
        """Head j of the n [64][hd] blocks side by side in the L2 buffer b ([64][n * hd]) as 8 x 8 tiles in (row
        block, column block) order."""
        if n == 1:
            return b.reshape(8, 8, nb, 8).transpose(0, 2, 1, 3)
        v = b.reshape(8, 8, n, nb, 8)[:, :, j : j + 1, :, :]
        return v.transpose(0, 2, 3, 1, 4)

    def untile(b):  # tiles (row block, column block) read back as the [64][hd] rows
        return b.reshape(8, nb, 8, 8).transpose(0, 2, 1, 3)

    if kind == "q":  # tile (R = m1 * 4 + mi, k1) is block (mi, k1, m1)
        blocks_out = lambda b: b.reshape(2, 4, nb, 72).transpose(
            1, 2, 0, 3
        )  # noqa: E731
    elif kind == "k":  # tile (R = ri * 2 + r1, k1) is block (ri, k1, r1)
        blocks_out = lambda b: b.reshape(4, 2, nb, 72).transpose(
            0, 2, 1, 3
        )  # noqa: E731
    elif (
        HB == 1
    ):  # V's tile (R = k1, K1 = ri * 2 + r1), transposed, is block (ri, k1, r1)
        blocks_out = lambda b: b.reshape(8, 4, 2, 72).transpose(  # noqa: E731
            1, 0, 2, 3
        )
    else:  # V's tile (R = k1, K1 = h * 8 + ri * 2 + r1), transposed, is block (ri, k1, r1) of half h
        blocks_out = lambda b: b.reshape(8, HB, 4, 2, 72).transpose(  # noqa: E731
            1, 2, 0, 3, 4
        )

    def steps_out(b, hr):
        """Where the core's tiles of row step hr (8-row blocks R = 4 hr .. 4 hr + 3, column blocks cb) go in the
        packed block b, in the order the core makes them ((R, cb), each 72 B)."""
        if kind == "q":  # tile (R = m1 * 4 + mi, k1) is block (mi, k1, m1): m1 = hr
            return b.reshape(4, nb, 2, 72)[:, :, hr : hr + 1, :]
        if (
            kind == "k"
        ):  # tile (R = ri * 2 + r1, k1) is block (ri, k1, r1): ri = 2 hr + R // 2
            v = b.reshape(4, nb, 2, 72)[2 * hr : 2 * hr + 2, :, :, :]
            return v.transpose(0, 2, 1, 3)
        # V's tile (R = k1, cb = h * 8 + ri * 2 + r1), transposed, is block (ri, k1, r1) of half h: k1 = 4 hr + R
        v = b.reshape(HB, 4, 8, 2, 72)[:, :, 4 * hr : 4 * hr + 4, :, :]
        return v.transpose(2, 0, 1, 3, 4)

    from ml_dtypes import bfloat16

    log2e_8 = float(
        bfloat16(1.4426950408889634 / math.sqrt(hd))
    )  # the scale as a bf16 value
    pre = f"rope{kind}"
    xin, xc = air.channel(pre + "InL3", size=[X]), air.channel(pre + "In", size=[X, 1])
    pin, pc = air.channel(pre + "PkL1", size=[X, 1]), air.channel(
        pre + "PkL3", size=[X]
    )
    if kind != "v":
        lin, lc = air.channel(pre + "LutL3", size=[X]), air.channel(
            pre + "Lut", size=[X, 1]
        )
    if kind != "q":
        oin, oc = air.channel(pre + "OutL1", size=[X, 1]), air.channel(
            pre + "OutL3", size=[X]
        )
    with air.segment(name=f"rope{kind}_seg") as seg:

        @seg.body
        def _():
            sp = seg.private()
            l2x = [
                [air.alloc([64, hg * hd], bf16, scope=sp, column=x) for _ in range(2)]
                for x in range(X)
            ]
            l2p = [air.alloc([PSZ], i8, scope=sp, column=x) for x in range(X)]
            l2l = (
                [air.alloc([64, hd], bf16, scope=sp, column=x) for x in range(X)]
                if kind != "v"
                else None
            )
            l2o = (
                [air.alloc([64, hd], bf16, scope=sp, column=x) for x in range(X)]
                if kind != "q"
                else None
            )
            pp = int(kind == "v")
            # DDR side: contiguous blocks
            for x in range(X):
                for lb in air.sequential(0, spt // 64):
                    s0, blk = lb * 64 + x * spt, lb + x * (spt // 64)
                    if kind != "v":
                        lin.put(lut[s0 : s0 + 64, 0:1, :], indices=[x])
                    for g in air.sequential(0, heads // hg):
                        c0 = col_off + g * hg * hd
                        xin.put(QKV[s0 : s0 + 64, c0 : c0 + hg * hd], indices=[x])
                        pq = pp if kind != "q" else 0
                        if kind != "q":
                            oc.get(
                                out4[
                                    g * hg : g * hg + hg, blk : blk + 1, pp : pp + 1, :
                                ],
                                indices=[x],
                            )
                        pc.get(
                            pk4[g * hg : g * hg + hg, blk : blk + 1, pq : pq + 1, :],
                            indices=[x],
                        )
            # memtile side: tiles to the core, blocks and rows back in the operands' orders
            for x in range(X):
                for lb in air.sequential(0, spt // 64):
                    if kind != "v":
                        lin.get(l2l[x], indices=[x])
                        lc.put(tiles(l2l[x]), indices=[x, 0])
                    for g in air.sequential(0, heads // hg, 2):
                        for u in range(2):
                            xin.get(l2x[x][u], indices=[x])
                            for j in range(hg):
                                if RH == 1:
                                    xc.put(tiles(l2x[x][u], j, hg), indices=[x, 0])
                                    continue
                                for hr in range(RH):
                                    v = l2x[x][u].reshape(8, 8, hg, nb, 8)
                                    v = v[hr * rr : hr * rr + rr, :, j : j + 1, :, :]
                                    xc.put(v.transpose(0, 2, 3, 1, 4), indices=[x, 0])
                        for j in air.sequential(2 * hg):
                            if RH == 1:
                                if kind != "q":
                                    oin.get(l2o[x], indices=[x, 0])
                                    oc.put(untile(l2o[x]), indices=[x])
                                pin.get(l2p[x], indices=[x, 0])
                                pc.put(blocks_out(l2p[x]), indices=[x])
                                continue
                            for hr in range(RH):  # each step's tiles into their places
                                if kind != "q":
                                    o_v = l2o[x].reshape(8, 8, nb, 8)
                                    o_v = o_v[hr * rr : hr * rr + rr, :, :, :]
                                    oin.get(o_v.transpose(0, 2, 1, 3), indices=[x, 0])
                                pin.get(steps_out(l2p[x], hr), indices=[x, 0])
                            if kind != "q":
                                oc.put(l2o[x], indices=[x])
                            pc.put(l2p[x], indices=[x])
            with air.herd(
                [range(X), range(1)], name=f"rope{kind}_herd", shape=(X, 1)
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    c = (
                        air.alloc([8, nb, 64], bf16, scope=p, vector=32)
                        if kind != "v"
                        else None
                    )
                    qs = (
                        air.alloc([rr, nb, 64], f32, scope=p, vector=32)
                        if kind == "q"
                        else None
                    )
                    h2 = nb // 2  # x1 is column blocks 0 .. h2, x2 the rest

                    def step(hr):
                        # rows rr * 8 of a head's 64-row block (all of it at head dim 64)
                        cr = c[hr * rr : hr * rr + rr, :, :] if c is not None else None
                        x = air.alloc(
                            [rr, nb, 64], bf16, scope=p, vector=32
                        )  # tiles (R, column block)
                        l1_pk = air.alloc([PSZ // RH], i8, scope=p)
                        blocks = l1_pk.view_as(bfp16ebs8, [rr * nb])
                        xc.get(x, indices=[tx, ty])
                        if kind == "v":
                            o = air.alloc([rr, nb, 64], bf16, scope=p, vector=32)
                            o[:] = x[:]
                            ops.encode_bfp16(
                                x.reshape(rr * nb, 8, 8), blocks, transpose=True
                            )
                        else:
                            x1, x2 = ops.cast(x[:, 0:h2, :], f32), ops.cast(
                                x[:, h2:nb, :], f32
                            )
                            cs, sn = ops.cast(cr[:, 0:h2, :], f32), ops.cast(
                                cr[:, h2:nb, :], f32
                            )
                            lo, hi = x1 * cs - x2 * sn, x1 * sn + x2 * cs
                            if kind == "q":
                                qs[:, 0:h2, :] = (
                                    ops.cast(ops.cast(lo, bf16), f32) * log2e_8
                                )
                                qs[:, h2:nb, :] = (
                                    ops.cast(ops.cast(hi, bf16), f32) * log2e_8
                                )
                                ops.encode_bfp16(qs.reshape(rr * nb, 8, 8), blocks)
                            else:
                                o = air.alloc([rr, nb, 64], bf16, scope=p, vector=32)
                                o[:, 0:h2, :] = ops.cast(lo, bf16)
                                o[:, h2:nb, :] = ops.cast(hi, bf16)
                                ops.encode_bfp16(o.reshape(rr * nb, 8, 8), blocks)
                        if kind != "q":
                            oin.put(o, indices=[tx, ty])
                        pin.put(l1_pk, indices=[tx, ty])

                    for lb in air.sequential(0, spt // 64):
                        if kind != "v":
                            lc.get(c, indices=[tx, ty])
                        for hh in air.sequential(0, heads):
                            for hr in range(RH):
                                step(hr)
