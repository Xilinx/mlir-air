# (c) Copyright 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""bfp16 x bfp16 GEMM with f32 accumulation on all 32 NPU2 cores, the microkernel generated as AIE2P assembly.

C[M, N] = A[M, K] B[K, N]: A and B in bfp16ebs8 (blocks of 8 values sharing an exponent), C accumulated in f32 in
L1 and written as bf16. Each core of the hm x hn = 4 x 8 herd owns a tm x tn tile of C and walks K in steps of tk:
per step it receives one B tile (tn x tk) and one A strip (tm x tk) and calls the microkernel `gemm_stripe` once.
One pass computes an (hm * tm) x (hn * tn) block of C.

B-stationary dataflow: the outer loop runs over column groups; each column's B slice (all of K, in nch chunks) stays
in its memtile for every row group of that column group, and A is streamed in K steps (a ring of na buffers per
memtile). A row y of cores gets its A from memtile y, a column x its B from memtile x; C goes out through the
column's memtile, which reorders the core's blocked tile into row-major rows of a [N / tn][M][tn] C.

The microkernel (gen/g2.py) is generated from AIE2P scheduling rules and written as a standalone assembler
function, assembled by Peano into an object; kernels.cc has the C clear and the f32 -> bf16 cast.

DDR layouts (the host packs them):
  A: [M / tm][K / tk][m2][k1][m1 2][m0 8][k0 8] bfp16    B: [N / tn][K / tk][n2][k1][n1 2][n0 8][k0 8] bfp16
  C: [N / tn][M][tn] bf16
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import ops
from air.api.types import i8, i16, i32

# A segment that runs more than this many passes hangs (seen at 16 and more; 12 and fewer run).
MAX_PASSES = 12


class Config:
    def __init__(self, M, K, N, tm=64, tn=128, tk=64, hm=4, hn=8, na=8, nch=4, gseg=1):
        self.M, self.K, self.N = M, K, N
        self.tm, self.tn, self.tk, self.hm, self.hn, self.na, self.nch, self.gseg = (
            tm,
            tn,
            tk,
            hm,
            hn,
            na,
            nch,
            gseg,
        )
        self.a_strip = tm * tk * 9 // 8  # bfp16: 9 bytes per 8 values
        self.b_tile = tn * tk * 9 // 8
        self.c_tile = tm * tn
        self.m2, self.n2, self.k1 = tm // 16, tn // 16, tk // 8
        self.kt = K // tk
        self.gm = M // (hm * tm)  # row groups (inner loop)
        self.gn = N // (hn * tn)  # column groups (outer loop)
        assert (
            M % (hm * tm) == 0
            and N % (hn * tn) == 0
            and tm % 16 == 0
            and tn % 16 == 0
            and tk % 8 == 0
        )
        assert (
            self.kt % 2 == 0
            and self.kt % na == 0
            and nch <= self.kt
            and self.gn % gseg == 0
        )
        assert (
            gseg * self.gm <= MAX_PASSES
        ), f"{gseg * self.gm} passes per segment run (max {MAX_PASSES})"


def build(c, kernel_o):
    stripe = air.extern("gemm_stripe", link_with=kernel_o, scalars=[i32] * 6)
    zero_c = air.extern("zero_c_f32", link_with=kernel_o, scalars=[i32])
    cast = air.extern("c_f32_to_bf16", link_with=kernel_o, scalars=[i32])
    A = air.tensor([c.M // c.tm, c.kt, c.a_strip], i8, name="A")
    B = air.tensor([c.N // c.tn, c.kt, c.b_tile], i8, name="B")
    C = air.tensor([c.N // c.tn, c.M // c.tm, c.c_tile], i16, name="C")
    bch = air.channel("Bin", size=[c.hn, 1], broadcast_shape=[c.hn, c.hm])
    ach = air.channel("Ain", size=[1, c.hm], broadcast_shape=[c.hn, c.hm])
    co = air.channel("Cout", size=[c.hn, c.hm])
    al2 = air.channel("AinL2", size=[c.hm])
    bl2 = air.channel("BinL2", size=[c.hn])
    # K steps per held B chunk; with kt % nch != 0 the first chunks take one more
    chks = [c.kt // c.nch + (q < c.kt % c.nch) for q in range(c.nch)]

    with air.launch([range(c.gn // c.gseg)], name="gemm") as launch:

        @launch.body
        def _(gl):
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    l2_a = [
                        [
                            air.alloc([c.a_strip], i8, scope=seg.private(), column=y)
                            for _ in range(c.na)
                        ]
                        for y in range(c.hm)
                    ]
                    l2_b = [
                        [
                            air.alloc(
                                [chks[q], c.b_tile], i8, scope=seg.private(), column=x
                            )
                            for q in range(c.nch)
                        ]
                        for x in range(c.hn)
                    ]
                    l2_c = [
                        air.alloc(
                            [1, c.hm, c.c_tile], i16, scope=seg.private(), column=x
                        )
                        for x in range(c.hn)
                    ]

                    # DDR side, in the order the cores need the data (the runtime issues transfers in program order)
                    for o in air.sequential(c.gseg):
                        gn = gl * c.gseg + o
                        for x in range(c.hn):
                            t = gn * c.hn + x
                            bl2.put(B[t : t + 1, :, :], indices=[x])
                        for gm in air.sequential(c.gm):
                            for y in range(c.hm):
                                r = gm * c.hm + y
                                al2.put(A[r : r + 1, :, :], indices=[y])
                            for x in range(c.hn):
                                for y in range(c.hm):
                                    # the core's tile is [m1][m2][n2 n1 m0 n0]; the memtile writes it as
                                    # [m2][m1][n2 n1 m0 n0] and reads it out row-major below
                                    co.get(
                                        l2_c[x][0, y, :]
                                        .reshape(1, c.m2, 2, c.c_tile // (c.m2 * 2))
                                        .transpose(2, 0, 1, 3),
                                        indices=[x, y],
                                    )
                            for x in range(c.hn):
                                nt = gn * c.hn + x
                                ops.store(
                                    l2_c[x]
                                    .reshape(c.hm * c.tm // 8, c.n2 * 2, 8, 8)
                                    .transpose(0, 2, 1, 3),
                                    C[nt : nt + 1, gm * c.hm : (gm + 1) * c.hm, :],
                                )

                    # Memtile side: B held per column group (loaded once, sent to every row group), A streamed
                    for o in air.sequential(c.gseg):
                        for x in range(c.hn):
                            for q in range(c.nch):
                                bl2.get(l2_b[x][q], indices=[x])
                        for i in air.sequential(c.gm):
                            for x in range(c.hn):
                                for q in range(c.nch):
                                    bch.put(l2_b[x][q], indices=[x, 0])
                    for o in air.sequential(c.gseg):
                        for i in air.sequential(c.gm):
                            for k in air.sequential(0, c.kt, c.na):
                                for u in range(c.na):
                                    for y in range(c.hm):
                                        al2.get(l2_a[y][u], indices=[y])
                                        ach.put(l2_a[y][u], indices=[0, y])

                    with air.herd(
                        [range(c.hn), range(c.hm)],
                        name="herd_0",
                        shape=(c.hn, c.hm),
                        link_with=kernel_o,
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            aa = [
                                air.alloc([c.a_strip], i8, scope=h.private())
                                for _ in range(2)
                            ]
                            bb = [
                                air.alloc([c.b_tile], i8, scope=h.private())
                                for _ in range(2)
                            ]
                            acc = air.alloc(
                                [2, c.c_tile], i16, scope=h.private()
                            )  # f32 C
                            for p in air.sequential(c.gseg * c.gm):
                                zero_c(acc, c.c_tile)
                                for k2 in air.sequential(0, c.kt, 2):
                                    for u in range(2):
                                        bch.get(bb[u], indices=[tx, ty])
                                        ach.get(aa[u], indices=[tx, ty])
                                        stripe(
                                            aa[u],
                                            bb[u],
                                            acc,
                                            0,
                                            c.m2 * c.n2 * 128,
                                            c.c_tile // 2,
                                            c.m2,
                                            c.n2,
                                            c.k1,
                                        )
                                cast(
                                    acc, acc, c.c_tile
                                )  # in place: bf16 C in the first half
                                co.put(acc[0, :], indices=[tx, ty])

    return launch


def bfp16_blocks(X):
    """f32 [..., 8k] -> bfp16ebs8 bytes, groups of 8 along the last axis: shared exponent of the largest |x|, 8 int8
    mantissas, round to nearest even; a mantissa rounding out of [-128, 127] bumps the exponent (AIE2P's rule).
    """
    R = np.ascontiguousarray(X, np.float32).reshape(-1, 8).astype(np.float64)
    e = (
        ((np.abs(R).astype(np.float32).view(np.uint32) >> 23) & 0xFF)
        .astype(np.int64)
        .max(axis=1, keepdims=True)
    )
    for _ in range(3):
        mant = np.rint(R / np.ldexp(1.0, e - 127 - 6))
        over = ((mant > 127) | (mant < -128)).any(axis=1, keepdims=True)
        if not over.any():
            break
        e = e + over
    out = np.empty((R.shape[0], 9), np.uint8)
    out[:, 0] = np.clip(e[:, 0], 0, 255)
    out[:, 1:] = np.clip(mant, -128, 127).astype(np.int8).view(np.uint8)
    return out.reshape(-1)


def pack_a(c, A):  # [M/tm][K/tk][m2][k1][m1 2][m0 8][k0 8]
    t = A.reshape(c.M // c.tm, c.m2, 2, 8, c.kt, c.k1, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return bfp16_blocks(t)


def pack_b(c, W):  # W^T [N, K] -> [N/tn][K/tk][n2][k1][n1 2][n0 8][k0 8]
    t = W.T.reshape(c.N // c.tn, c.n2, 2, 8, c.kt, c.k1, 8).transpose(
        0, 4, 1, 5, 2, 3, 6
    )
    return bfp16_blocks(t)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--M", type=int, default=2048)
    p.add_argument("--K", type=int, default=2048)
    p.add_argument("--N", type=int, default=2048)
    p.add_argument(
        "--kernel-o",
        required=True,
        help="object with gemm_stripe, zero_c_f32, c_f32_to_bf16",
    )
    p.add_argument(
        "--compile-mode",
        default="compile-and-run",
        choices=["compile-and-run", "compile-only"],
    )
    p.add_argument("--perf-iters", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    c = Config(a.M, a.K, a.N)
    module = build(c, os.path.abspath(a.kernel_o)).build(target="npu2")
    if a.compile_mode == "compile-only":
        from air.backend.xrt import XRTBackend

        XRTBackend(
            verbose=a.verbose,
            target_device="npu2",
            output_format="none",
            omit_while_true_loop=False,
            omit_pingpong="all",
        ).compile(module)
        print("Compilation completed successfully!")
        return
    # Integer inputs in [-4, 3] are exact in bfp16 and every partial sum is exact in f32 (|C| < 2^24), so the
    # device result equals the bf16 rounding of the exact product.
    rng = np.random.default_rng(0)
    A = rng.integers(-4, 4, (a.M, a.K)).astype(np.float32)
    W = rng.integers(-4, 4, (a.K, a.N)).astype(np.float32)
    ref = (
        (A.astype(np.float64) @ W.astype(np.float64))
        .astype(np.float32)
        .astype(bfloat16)
    )
    ref = (
        ref.reshape(a.M, a.N // c.tn, c.tn).transpose(1, 0, 2).copy().view(np.int16)
    )  # [N/tn][M][tn] bf16 bits
    from air.backend.xrt_runner import XRTRunner

    # the design double-buffers its L1 and L2 tiles itself (omit_pingpong)
    runner = XRTRunner(
        verbose=a.verbose,
        omit_while_true_loop=False,
        omit_pingpong="all",
        n_perf_iters=a.perf_iters,
        perf_flops=(2.0 * a.M * a.K * a.N) if a.perf_iters > 0 else None,
        instance_name="gemm",
    )
    sys.exit(
        runner.run_test(
            module,
            inputs=[
                pack_a(c, A).view(np.int8).reshape(c.M // c.tm, c.kt, c.a_strip),
                pack_b(c, W).view(np.int8).reshape(c.N // c.tn, c.kt, c.b_tile),
            ],
            expected_outputs=[ref.reshape(c.N // c.tn, c.M // c.tm, c.c_tile)],
            rtol=0,
            atol=0,
        )
    )


if __name__ == "__main__":
    main()
