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
function, assembled by Peano into an object. Its first K step of a C tile writes the f32 tile instead of
accumulating (no clearing); a second generated function, gemm_stripe_cast, casts the tile to bf16 in place (round to
nearest even) once per pass.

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
from air.api.types import i8, i16, i32

# C tiles (tm x tn) the generated kernel is scheduled for, in order of preference
TILES = [(64, 112), (80, 96), (64, 128), (64, 64), (64, 96)]
L1_BYTES = 63 * 1024  # a core's 64 KB data memory less its stack
Q4K_PACKET = 2560  # a Q4_K packet of dq4k_bfp16: 32 columns x 128 K (nibbles, bf16 scales and mins)
MEMTILE_BYTES = 512 * 1024


class Config:
    def __init__(
        self,
        M,
        K,
        N,
        tm=None,
        tn=None,
        tk=64,
        hm=4,
        hn=8,
        na=2,
        nch=3,
        order="b",
        nb=2,
        q4k=False,
    ):
        if tm is None:
            # the first tile that divides the problem and fits L1 and the memtile
            for t in TILES:
                try:
                    self.__init__(
                        M, K, N, t[0], t[1], tk, hm, hn, na, nch, order, nb, q4k
                    )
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
        # "b": B held per column group, staggered columns; "s": A and B both streamed in K steps (nb B buffers)
        assert order in ("b", "s")
        self.order, self.nb = order, nb
        self.a_strip = tm * tk * 9 // 8  # bfp16: 9 bytes per 8 values
        self.b_tile = tn * tk * 9 // 8
        # q4k: B arrives as Q4_K packets (fused_prefill's dq4k_bfp16: two of 32 columns x 128 K, 2560 B each, per
        # K step), which the core dequantizes into its bfp16 B tile
        self.q4k = q4k
        assert not q4k or (tn == 64 and tk == 128)
        self.b_in = (
            2 * Q4K_PACKET if q4k else self.b_tile
        )  # B bytes per K step, as DDR and the memtile hold it
        self.c_tile = tm * tn
        self.m2, self.n2, self.k1 = tm // 16, tn // 16, tk // 8
        self.kt = K // tk
        self.gm = M // (hm * tm)  # row groups: passes per column group
        self.gn = N // (hn * tn)  # column groups
        assert M % (hm * tm) == 0 and N % (hn * tn) == 0 and K % tk == 0
        assert tm % 16 == 0 and tn % 16 == 0 and tk % 8 == 0
        assert self.kt % na == 0 and nch <= self.kt
        self.stag = math.gcd(self.gm, hn) if order == "b" else 1  # column blocks
        # K steps per held B chunk; with kt % nch != 0 the first chunks take one more
        self.chks = [self.kt // nch + (q < self.kt % nch) for q in range(nch)]
        l1 = 2 * self.a_strip + 2 * self.b_in + q4k * self.b_tile + 4 * self.c_tile
        assert l1 <= L1_BYTES, f"L1: {l1} B"
        held = self.kt * self.b_in if order == "b" else nb * self.b_in
        l2 = held + na * self.a_strip + hm * self.c_tile * 2
        assert l2 <= MEMTILE_BYTES, f"memtile: {l2} B (K too large for a held B slice)"
        assert order == "b" or self.kt % nb == 0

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


def kernels(kernel_o, name="gemm_stripe"):
    """The microkernel `name` and its C tile cast `name`_cast (gen/g2.py --obj-asm, --name) from kernel_o. The
    microkernel streams A and B and reads and writes C together: its operands are spread over the L1 banks.
    """
    stripe = air.extern(
        name,
        link_with=kernel_o,
        scalars=[i32] * 3,
        no_lock_acquires=True,
        spread_operands_across_banks=True,
    )
    cast = air.extern(
        name + "_cast", link_with=kernel_o, scalars=[i32], no_lock_acquires=True
    )
    return stripe, cast


def tensors(c, crow=False, names=("A", "B", "C")):
    """A [M / tm][K / tk][strip] and B [N / tn][K / tk][tile] packed bfp16 (as i8); C bf16 (as i16), [N / tn][M][tn]
    or, with crow, row-major [M][N]."""
    A = air.tensor([c.M // c.tm, c.kt, c.a_strip], i8, name=names[0])
    B = air.tensor([c.gn, c.hn, c.kt * c.b_in], i8, name=names[1])
    C = air.tensor(
        [c.M, c.N] if crow else [c.gn, c.hn, c.gm, c.hm * c.c_tile], i16, name=names[2]
    )
    return A, B, C


def emit(
    c,
    A,
    B,
    C,
    k,
    crow=False,
    prefix="",
    a_row=None,
    c_pass=None,
    epi=None,
    c_out=None,
    jobs=None,
    dq=None,
    b_cols=None,
):
    """The GEMM as one segment of the current launch body: C = A B with the tensors of `tensors` (C row-major
    [M][N] with crow), k = kernels(...) (the microkernel and the cast). `prefix` names its channels, segment and herd, so
    that several GEMMs can share one module.

    For a design that chains GEMMs and other kernels on one set of tensors:
      a_row(r)  A's region for row tile r (all of K, a_strip bytes per K step; default A[r]); its element type is
                A's, so A may be another kernel's i16 output;
      c_pass(g, x, r)  C's region for row group r of N tile (g, x) (default: as `tensors` lays C out);
      epi, c_out  an epilogue in place of the bf16 cast: epi(acc) emits the code that turns the f32 C tile (acc, as
                bytes) into the first c_out 16-bit C elements of the buffer, already in their final order (no memtile
                reorder).
    With c.order "s" A and B both stream in K steps (no held B slice: K is not limited by the memtile).
      jobs      several GEMMs of these shapes one after the other in the one segment, a list of (a_row, B,
                c_pass) per GEMM (A, B and C's regions of each); the cores and memtiles loop over them, the
                DDR side takes each one's regions in turn. B may be a callable that builds the region inside the
                segment, for an offset that is a kernel argument (the segment is IsolatedFromAbove).
      dq        with c.q4k: dq(b, bt) emits the call that dequantizes a K step's two Q4_K packets (b, b_in bytes)
                into the bfp16 B tile bt (fused_prefill's dq4k2_bfp16: the first packet the tile's columns 0..31, the
                second 32..63).
      b_cols    b_cols(B, g, x): column x's region of a job's B for column group g (its K steps in order, kt * b_in
                bytes), for a B not laid out as `tensors` lays it out (default B[g, x]); streamed B only.
    """
    assert (dq is not None) == c.q4k
    assert b_cols is None or c.order == "s"
    stripe, cast = k
    bch = air.channel(prefix + "Bin", size=[c.hn, 1], broadcast_shape=[c.hn, c.hm])
    ach = air.channel(prefix + "Ain", size=[1, c.hm], broadcast_shape=[c.hn, c.hm])
    co = air.channel(prefix + "Cout", size=[c.hn, c.hm])
    al2 = air.channel(prefix + "AinL2", size=[c.hm])
    bl2 = air.channel(prefix + "BinL2", size=[c.hn])
    cl3 = air.channel(prefix + "CoutL3", size=[c.hn])
    passes = c.gn * c.gm
    jobs = jobs or [(None, B, None)]
    nj = len(jobs)
    streamed = c.order == "s"
    a_dt = A.dtype
    a_len = c.a_strip // np.dtype(a_dt.np_dtype).itemsize  # A elements per K step
    a_row = a_row or (lambda r: A[r : r + 1, :, :])
    c_out = c_out or c.c_tile
    c_dt = C.dtype  # the C buffers' element type (16-bit: bf16 or its bits)
    if c_pass is None:
        # rows of row group r, the tn columns of N tile (g, x)
        Cv = C.reshape(c.gm, c.hm * c.tm, c.gn, c.hn, c.tn) if crow else C

        def c_pass(g, x, r):
            if crow:
                return Cv[r : r + 1, :, g : g + 1, x : x + 1, :]
            return Cv[g : g + 1, x : x + 1, r : r + 1, :]

    jobs = [(ar or a_row, b, cp or c_pass) for ar, b, cp in jobs]
    with air.segment(name=prefix + "seg") as seg:

        @seg.body
        def _():
            l2_a = [
                [
                    air.alloc([a_len], a_dt, scope=seg.private(), column=y)
                    for _ in range(c.na)
                ]
                for y in range(c.hm)
            ]
            if streamed:
                l2_b = [
                    [
                        air.alloc([c.b_in], i8, scope=seg.private(), column=x)
                        for _ in range(c.nb)
                    ]
                    for x in range(c.hn)
                ]
            else:
                l2_b = [
                    [
                        air.alloc(
                            [c.chks[q], c.b_in], i8, scope=seg.private(), column=x
                        )
                        for q in range(c.nch)
                    ]
                    for x in range(c.hn)
                ]
            l2_c = [
                air.alloc([1, c.hm, c_out], c_dt, scope=seg.private(), column=x)
                for x in range(c.hn)
            ]

            # Memtile side. C: the core's tile is [m1][m2][n2 n1 m0 n0]; the memtile writes it as
            # [m2][m1][n2 n1 m0 n0] and reads it out row-major. An epilogue's output is already in order.
            for p in air.sequential(passes * nj):
                for x in range(c.hn):
                    for y in range(c.hm):
                        if epi is not None:
                            co.get(l2_c[x][0, y, :], indices=[x, y])
                            continue
                        co.get(
                            l2_c[x][0, y, :]
                            .reshape(1, c.m2, 2, c.c_tile // (c.m2 * 2))
                            .transpose(2, 0, 1, 3),
                            indices=[x, y],
                        )
                for x in range(c.hn):
                    if epi is not None:
                        cl3.put(l2_c[x], indices=[x])
                        continue
                    cl3.put(
                        l2_c[x]
                        .reshape(c.hm * c.tm // 8, c.n2 * 2, 8, 8)
                        .transpose(0, 2, 1, 3),
                        indices=[x],
                    )
            if streamed:
                # B: streamed in K steps through a ring of nb buffers
                for p in air.sequential(passes * nj):
                    for kk in air.sequential(0, c.kt, c.nb):
                        for u in range(c.nb):
                            for x in range(c.hn):
                                bl2.get(l2_b[x][u], indices=[x])
                                bch.put(l2_b[x][u], indices=[x, 0])
            else:
                # B: columns with the same offset load together; each load is sent once per pass it serves
                for _j in air.sequential(nj):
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
            for p in air.sequential(passes * nj):
                for kk in air.sequential(0, c.kt, c.na):
                    for u in range(c.na):
                        for y in range(c.hm):
                            al2.get(l2_a[y][u], indices=[y])
                            ach.put(l2_a[y][u], indices=[0, y])

            # DDR side, in the order the cores need the data, a GEMM (job) at a time. B: a column's slices in its
            # load order.
            for a_row, B, c_pass in jobs:
                B = (
                    B() if callable(B) else B
                )  # a job's B region, built here: its offset may be a kernel argument
                if not streamed:
                    for x in range(c.hn):
                        loads = c.col_loads(x)
                        bl2.put(B[:, x : x + 1, :], indices=[x])
                        if (
                            len(loads) > c.gn
                        ):  # an offset column ends on part of group 0 again
                            bl2.put(B[0:1, x : x + 1, :], indices=[x])
                # b_cols takes a column group as a Python int
                for p in range(c.gn) if b_cols is not None else air.sequential(c.gn):
                    for i in air.sequential(c.gm):
                        for y in range(c.hm):
                            al2.put(a_row(i * c.hm + y), indices=[y])
                        if streamed:
                            for x in range(c.hn):
                                bl2.put(
                                    (
                                        b_cols(B, p, x)
                                        if b_cols is not None
                                        else B[p : p + 1, x : x + 1, :]
                                    ),
                                    indices=[x],
                                )
                # C: one get per pass, as the memtile sends it. A column without offset is one loop nest; an offset
                # column's runs of row groups are a site each.
                for x in range(c.hn):
                    runs = c.c_runs(x)
                    if len(runs) == c.gn:
                        for g in air.sequential(c.gn):
                            for i in air.sequential(c.gm):
                                cl3.get(c_pass(g, x, i), indices=[x])
                        continue
                    for g, r0, n in runs:
                        for v in air.sequential(n):
                            cl3.get(c_pass(g, x, r0 + v), indices=[x])

            with air.herd(
                [range(c.hn), range(c.hm)],
                name=prefix + "herd",
                shape=(c.hn, c.hm),
            ) as h:

                @h.body
                def _(tx, ty):
                    # the f32 C tile: written by the first K step, cast to bf16 in place (its first half) once per
                    # pass
                    acc = air.alloc([c.c_tile * 4], i8, scope=h.private())
                    if c.q4k:  # the dequantized B tile
                        bt = air.alloc([c.b_tile], i8, scope=h.private())
                    for p in air.sequential(passes * nj):
                        for kk in air.sequential(c.kt):
                            # one A and one B buffer per K step: AIR's ping-pong transform doubles them
                            b1 = air.alloc([c.b_in], i8, scope=h.private())
                            a1 = air.alloc([a_len], a_dt, scope=h.private())
                            bch.get(b1, indices=[tx, ty])
                            if c.q4k:
                                dq(b1, bt)
                            ach.get(a1, indices=[tx, ty])
                            stripe(
                                a1,
                                bt if c.q4k else b1,
                                acc,
                                0,
                                c.m2 * c.n2 * 128,
                                kk == 0,  # first K step: C = A B
                            )
                        if epi is None:
                            cast(acc, acc, c.c_tile)
                        else:
                            epi(acc)
                        co.put(
                            acc[0 : c_out * 2], indices=[tx, ty]
                        )  # bytes of 16-bit C


def build(c, kernel_o, crow=False):
    k = kernels(kernel_o)
    A, B, C = tensors(c, crow)
    with air.launch([range(1)], name="gemm") as launch:

        @launch.body
        def _(gl):
            emit(c, A, B, C, k, crow)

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
        ref.reshape(a.M, a.N // c.tn, c.tn).transpose(1, 0, 2).copy().view(np.int16)
    )  # [N/tn][M][tn] bf16 bits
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
            expected_outputs=[ref.reshape(c.gn, c.hn, c.gm, c.hm * c.c_tile)],
            rtol=0,
            atol=0,
        )
    )


if __name__ == "__main__":
    main()
