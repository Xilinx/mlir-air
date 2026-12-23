# (c) Copyright 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""bfp16 x bfp16 GEMM with f32 accumulation on all 32 NPU2 cores, the microkernel generated as AIE2P assembly.

C[M, N] = A[M, K] B[K, N]: A and B in bfp16ebs8 (blocks of 8 values sharing an exponent), C accumulated in f32 in
L1 and written as bf16. Each core of the hm x hn = 4 x 8 herd owns a tm x tn tile of C and walks K in steps of tk:
per step it receives one B tile (tn x tk) and one A strip (tm x tk) and calls the microkernel `gemm_stripe` once.
A pass computes an (hm * tm) x (hn * tn) block of C: a row group of A times a column group of B.

B-stationary: each column's B slice (all of K, in nch chunks) stays in its memtile for every row group of its column
group, so B is read from DDR about once and A once per column group. A row y of cores gets its A from memtile y
(a ring of na K-step buffers), a column x its B from memtile x; C goes out through the column's memtile, which
reorders the core's blocked tile into rows of a [N / tn][M][tn] C.

Staggered columns: all columns walk the row groups together (A is broadcast along a row), but the columns are split
into stag blocks and block j switches to its next column group j * gm / stag passes after block 0. So the memtiles
do not all reload B at the same pass: while one block loads its next slice, the others compute. A column with an
offset starts part way into column group 0 and finishes group 0's first row groups at the very end; its first and
last loads serve fewer passes than the others (AIR counts each load's sends separately).

The microkernel (gen/g2.py) is generated from AIE2P scheduling rules and written as a standalone assembler
function, assembled by Peano into an object. The f32 C tile is cleared and cast to bf16 (round to nearest even, in
place) by air.api code (ops.fill, ops.cast) on two views of one L1 byte buffer.

DDR layouts (the host packs them):
  A: [M / tm][K / tk][m2][k1][m1 2][m0 8][k0 8] bfp16    B: [N / tn][K / tk][n2][k1][n1 2][n0 8][k0 8] bfp16
  C: [N / tn][M][tn] bf16
"""

import argparse
import math
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8, i32

# C tiles (tm x tn) the generated kernel is scheduled for, in order of preference
TILES = [(64, 112), (80, 96), (64, 128), (64, 64)]
L1_BYTES = 63 * 1024  # a core's 64 KB data memory less its stack
MEMTILE_BYTES = 512 * 1024


class Config:
    def __init__(self, M, K, N, tm=None, tn=None, tk=64, hm=4, hn=8, na=2, nch=3):
        if tm is None:
            # the first tile that divides the problem and fits L1 and the memtile
            for t in TILES:
                try:
                    self.__init__(M, K, N, t[0], t[1], tk, hm, hn, na, nch)
                    return
                except AssertionError:
                    continue
            raise AssertionError(
                f"no C tile in {TILES} divides M = {M}, N = {N} on a {hm} x {hn} "
                f"herd and fits L1 and the memtile at K = {K}"
            )
        self.M, self.K, self.N = M, K, N
        self.tm, self.tn, self.tk, self.hm, self.hn, self.na, self.nch = (
            tm,
            tn,
            tk,
            hm,
            hn,
            na,
            nch,
        )
        self.a_strip = tm * tk * 9 // 8  # bfp16: 9 bytes per 8 values
        self.b_tile = tn * tk * 9 // 8
        self.c_tile = tm * tn
        self.m2, self.n2, self.k1 = tm // 16, tn // 16, tk // 8
        self.kt = K // tk
        self.gm = M // (hm * tm)  # row groups: passes per column group
        self.gn = N // (hn * tn)  # column groups
        assert M % (hm * tm) == 0 and N % (hn * tn) == 0 and K % tk == 0
        assert tm % 16 == 0 and tn % 16 == 0 and tk % 8 == 0
        assert self.kt % na == 0 and nch <= self.kt
        self.stag = math.gcd(self.gm, hn)  # column blocks
        # K steps per held B chunk; with kt % nch != 0 the first chunks take one more
        self.chks = [self.kt // nch + (q < self.kt % nch) for q in range(nch)]
        l1 = 2 * self.a_strip + 2 * self.b_tile + 4 * self.c_tile
        assert l1 <= L1_BYTES, f"L1: {l1} B"
        l2 = self.kt * self.b_tile + na * self.a_strip + hm * self.c_tile * 2
        assert l2 <= MEMTILE_BYTES, f"memtile: {l2} B (K too large for a held B slice)"

    def col_offset(self, x):
        """Passes column x runs ahead of column 0 in its column-group walk."""
        return x // (self.hn // self.stag) * (self.gm // self.stag)

    def col_loads(self, x):
        """[column group, first row group, passes] of each B slice column x loads, in order. Pass p computes row
        group p % gm everywhere; column x is on column group (p + offset) // gm (mod gn).
        """
        out = []
        for p in range(self.gn * self.gm):
            g = (p + self.col_offset(x)) // self.gm % self.gn
            if out and out[-1][0] == g and (p + self.col_offset(x)) % self.gm:
                out[-1][2] += 1
            else:
                out.append([g, p % self.gm, 1])
        return out

    def c_runs(self, x):
        """[column group, first row group, passes] of column x's C, in pass order: a run of consecutive row groups
        of one column group (a load that wraps around the row groups is two runs)."""
        out = []
        for p in range(self.gn * self.gm):
            g = (p + self.col_offset(x)) // self.gm % self.gn
            r = p % self.gm
            if out and out[-1][0] == g and r:
                out[-1][2] += 1
            else:
                out.append([g, r, 1])
        return out


def build(c, kernel_o):
    stripe = air.extern("gemm_stripe", link_with=kernel_o, scalars=[i32] * 6)
    A = air.tensor([c.M // c.tm, c.kt, c.a_strip], i8, name="A")
    B = air.tensor(
        [c.gn, c.hn, c.kt * c.b_tile], i8, name="B"
    )  # [N / tn][K / tk][tile]
    C = air.tensor(
        [c.gn, c.hn, c.gm, c.hm * c.c_tile * 2], i8, name="C"
    )  # [N / tn][M][tn] bf16
    bch = air.channel("Bin", size=[c.hn, 1], broadcast_shape=[c.hn, c.hm])
    ach = air.channel("Ain", size=[1, c.hm], broadcast_shape=[c.hn, c.hm])
    co = air.channel("Cout", size=[c.hn, c.hm])
    al2 = air.channel("AinL2", size=[c.hm])
    bl2 = air.channel("BinL2", size=[c.hn])
    cl3 = air.channel("CoutL3", size=[c.hn])
    passes = c.gn * c.gm

    with air.launch([range(1)], name="gemm") as launch:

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
                                [c.chks[q], c.b_tile],
                                i8,
                                scope=seg.private(),
                                column=x,
                            )
                            for q in range(c.nch)
                        ]
                        for x in range(c.hn)
                    ]
                    l2_c = [
                        air.alloc(
                            [1, c.hm, c.c_tile * 2], i8, scope=seg.private(), column=x
                        )
                        for x in range(c.hn)
                    ]

                    # Memtile side. C: the core's tile is [m1][m2][n2 n1 m0 n0]; the memtile writes it as
                    # [m2][m1][n2 n1 m0 n0] and reads it out row-major.
                    for p in air.sequential(passes):
                        for x in range(c.hn):
                            for y in range(c.hm):
                                co.get(
                                    l2_c[x][0, y, :]
                                    .reshape(1, c.m2, 2, c.c_tile // c.m2)
                                    .transpose(2, 0, 1, 3),
                                    indices=[x, y],
                                )
                        for x in range(c.hn):
                            cl3.put(
                                l2_c[x]
                                .reshape(c.hm * c.tm // 8, c.n2 * 2, 8, 16)
                                .transpose(0, 2, 1, 3),
                                indices=[x],
                            )
                    # B: columns with the same offset load together; each load is sent once per pass it serves
                    for off in sorted({c.col_offset(x) for x in range(c.hn)}):
                        cols = [x for x in range(c.hn) if c.col_offset(x) == off]
                        for _, _, n in c.col_loads(cols[0]):
                            for x in cols:
                                for q in range(c.nch):
                                    bl2.get(l2_b[x][q], indices=[x])
                            for i in air.sequential(n):
                                for x in cols:
                                    for q in range(c.nch):
                                        bch.put(l2_b[x][q], indices=[x, 0])
                    # A: streamed in K steps through a ring of na buffers
                    for p in air.sequential(passes):
                        for k in air.sequential(0, c.kt, c.na):
                            for u in range(c.na):
                                for y in range(c.hm):
                                    al2.get(l2_a[y][u], indices=[y])
                                    ach.put(l2_a[y][u], indices=[0, y])

                    # DDR side, in the order the cores need the data. B: a column's slices in its load order.
                    for x in range(c.hn):
                        loads = c.col_loads(x)
                        bl2.put(B[:, x : x + 1, :], indices=[x])
                        if (
                            len(loads) > c.gn
                        ):  # an offset column ends on part of group 0 again
                            bl2.put(B[0:1, x : x + 1, :], indices=[x])
                    for p in air.sequential(c.gn):
                        for i in air.sequential(c.gm):
                            for y in range(c.hm):
                                r = i * c.hm + y
                                al2.put(A[r : r + 1, :, :], indices=[y])
                    # C: one get per pass, as the memtile sends it. A column without offset is one loop nest; an
                    # offset column's runs of row groups are a site each.
                    for x in range(c.hn):
                        runs = c.c_runs(x)
                        if len(runs) == c.gn:
                            for g in air.sequential(c.gn):
                                for i in air.sequential(c.gm):
                                    cl3.get(
                                        C[g : g + 1, x : x + 1, i : i + 1, :],
                                        indices=[x],
                                    )
                            continue
                        for g, r0, n in runs:
                            for v in air.sequential(n):
                                r = r0 + v
                                cl3.get(
                                    C[g : g + 1, x : x + 1, r : r + 1, :], indices=[x]
                                )

                    with air.herd(
                        [range(c.hn), range(c.hm)],
                        name="herd_0",
                        shape=(c.hn, c.hm),
                        link_with=kernel_o,
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            # the f32 C tile, cast to bf16 in place (its first half) once per pass
                            acc = air.alloc([c.c_tile * 4], i8, scope=h.private())
                            acc_f32 = acc.view_as(f32, [c.c_tile], vector=16)
                            acc_bf16 = acc.view_as(bf16, [c.c_tile], vector=32)
                            for p in air.sequential(passes):
                                ops.fill(acc_f32, 0.0)
                                for k in air.sequential(c.kt):
                                    # one A and one B buffer per K step: AIR's ping-pong transform doubles them
                                    b1 = air.alloc([c.b_tile], i8, scope=h.private())
                                    a1 = air.alloc([c.a_strip], i8, scope=h.private())
                                    bch.get(b1, indices=[tx, ty])
                                    ach.get(a1, indices=[tx, ty])
                                    stripe(
                                        a1,
                                        b1,
                                        acc,
                                        0,
                                        c.m2 * c.n2 * 128,
                                        c.c_tile // 2,
                                        c.m2,
                                        c.n2,
                                        c.k1,
                                    )
                                acc_bf16[:] = ops.cast(acc_f32[:], bf16)
                                co.put(acc[0 : c.c_tile * 2], indices=[tx, ty])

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
    p.add_argument("--N", type=int, default=1792)
    p.add_argument(
        "--tile",
        action="store_true",
        help="print the C tile (tm tn) this problem uses and exit (the kernel is generated for it)",
    )
    p.add_argument(
        "--kernel-o",
        help="object with gemm_stripe",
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
    if a.tile:
        print(c.tm, c.tn)
        return
    assert a.kernel_o, "--kernel-o is required"
    module = build(c, os.path.abspath(a.kernel_o)).build(target="npu2")
    if a.compile_mode == "compile-only":
        from air.backend.xrt import XRTBackend

        XRTBackend(
            verbose=a.verbose,
            target_device="npu2",
            output_format="none",
            omit_while_true_loop=False,
            omit_pingpong="L2",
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
        ref.reshape(a.M, a.N // c.tn, c.tn).transpose(1, 0, 2).copy().view(np.int8)
    )  # [N/tn][M][tn] bf16 bytes
    from air.backend.xrt_runner import XRTRunner

    # AIR double-buffers the cores' A and B (L1 ping-pong); the memtile buffers are the design's own (no L2 ping-pong)
    runner = XRTRunner(
        verbose=a.verbose,
        omit_while_true_loop=False,
        omit_pingpong="L2",
        n_perf_iters=a.perf_iters,
        perf_flops=(2.0 * a.M * a.K * a.N) if a.perf_iters > 0 else None,
        instance_name="gemm",
    )
    sys.exit(
        runner.run_test(
            module,
            inputs=[
                pack_a(c, A).view(np.int8).reshape(c.M // c.tm, c.kt, c.a_strip),
                pack_b(c, W).view(np.int8).reshape(c.gn, c.hn, c.kt * c.b_tile),
            ],
            expected_outputs=[ref.reshape(c.gn, c.hn, c.gm, c.hm * c.c_tile * 2)],
            rtol=0,
            atol=0,
        )
    )


if __name__ == "__main__":
    main()
