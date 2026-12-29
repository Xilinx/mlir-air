# (c) Copyright 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""MX GEMM on NPU3 cores, the microkernel generated as AIE4 assembly.

C[M, N] = A[M, K] B[K, N]: A and B in an OCP MX format (MXINT8 or MXFP8 E4M3, one E8M0 exponent per 32 values
along K), C written as bf16. The microkernel `gemm_mx` (gen/mxgen.py) computes a 64 x 64 block of C over all of K
in the core's accumulators.

Dataflow on a cols x rows herd:
- A is read from DDR once and kept in every column's memtile.
- Each core keeps one 64-column panel of B (K x 64) in L1. The row tiles of A stream past it, and for each tile
  the core returns one 64 x 64 block of C.
- Each tile of A is split in two halves, one per core input channel, because the kernel consumes A faster than a
  single channel delivers it. The column's memtile broadcasts both halves to all cores of the column.
- At the start of each pass, the B panels of the column's cores are sent on the same two channels, split the same
  way. Each core copies its own panel (gemm_mx_load_b) and ignores the others. This way each input channel only
  ever fills the same two buffers, alternately, which lowers to one circular chain of two DMA descriptors.
- C goes from the cores to their column's memtile and from there to DDR on two channels.
- With --seg S, K is split into S segments, one kernel call each (gemm_mx_s0 ... gemm_mx_s<S-1>). The accumulators
  keep their values between the calls. A channel buffer then holds half a segment, which leaves room in L1 for B
  panels with K up to 1024.

DDR layouts (the host packs them): a 132-byte vector is 4 blocks of (exponent byte, 32 elements).
  A: [M / 64][2][S][K / 128 / S][32 vectors], vector k = rows 2k, 2k + 1 of a 64-wide K chunk; half h of
     segment s goes on input channel h
  B: [N / 64][2][S][K / 128 / S][32 vectors], vector j = columns 2j, 2j + 1 of a K chunk
  C: [N / 64][M][64] bf16 (column panels)
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16, float8_e4m3fn

from air import api as air
from air.api.types import i8, i16, i32

CHUNK = 32 * 132  # bytes of one 64-wide K chunk of 64 rows (A) or 64 columns (B)
L1_BYTES = 126 * 1024  # a core's 128 KB less its stack
MEMTILE_BYTES = 3 * 1024 * 1024


class Config:
    def __init__(self, M, K, N, cols=1, rows=1, seg=1):
        self.M, self.K, self.N = M, K, N
        self.cols, self.rows = cols, rows  # herd: a column's rows share its memtile
        assert M % 128 == 0 and K % 128 == 0, "M and K multiples of 128"
        assert N % 64 == 0, "N a multiple of 64"
        self.nk = K // 64
        # Number of K segments: a tile of A (and a B panel) arrives one segment per kernel call, so L1 only
        # holds two half-segments of A per input channel next to the full B panel.
        self.seg = seg
        assert self.nk % (2 * seg) == 0, f"K a multiple of {128 * seg}"
        self.mt = M // 64  # row tiles
        self.np = N // 64  # column panels
        # In each pass every core computes one panel: core (x, y) takes panel (pass * cols + x) * rows + y.
        assert self.np % (cols * rows) == 0, f"N a multiple of {64 * cols * rows}"
        self.npass = self.np // (cols * rows)
        # Transfers per pass on a core input channel: the column's B panels, then the row tiles of A. The two
        # buffers of the channel alternate; with an odd count consecutive passes start on different buffers,
        # so the core loop then handles passes in pairs.
        self.per = (rows + self.mt) * seg
        self.pair = 2 if self.per % 2 else 1
        assert (
            self.npass % self.pair == 0
        ), f"N a multiple of {64 * cols * rows * self.pair}"
        # Passes served by one fill of A in the memtile. A memtile lock counts at most 63 sends, so larger N
        # refills A.
        self.npg = max(
            g
            for g in range(self.pair, min(self.npass, 62) + 1, self.pair)
            if self.npass % g == 0
        )
        self.a_half = self.nk // 2 * CHUNK  # half a row tile of A, or of B's panel
        # what one input channel delivers for one kernel call: half a segment
        self.piece = self.a_half // seg
        self.b_panel = self.nk * CHUNK
        # L1: B's panel; two buffers for each input channel, two for C's block
        l1 = self.b_panel + 4 * self.piece + 2 * 64 * 64 * 2
        assert l1 <= L1_BYTES, f"L1: {l1} B (K = {K} too large for {seg} segments)"
        l2 = 2 * self.mt * self.a_half + rows * (self.b_panel + 2 * 64 * 64 * 2)
        assert l2 <= MEMTILE_BYTES, f"memtile: {l2} B (M x K too large)"


def build(c, kernel_o):
    sfx = lambda s: "" if c.seg == 1 else "_s%d" % s
    gemm = [
        air.extern("gemm_mx" + sfx(s), link_with=kernel_o, no_lock_acquires=True)
        for s in range(c.seg)
    ]
    load_b = [
        air.extern(
            "gemm_mx_load_b" + sfx(s),
            link_with=kernel_o,
            scalars=[i32],
            no_lock_acquires=True,
        )
        for s in range(c.seg)
    ]
    C_, R_ = c.cols, c.rows
    A = air.tensor([c.mt, 2, c.a_half], i8, name="A")
    B = air.tensor([c.np, 2, c.a_half], i8, name="B")
    # C is stored by column panels so that each 64 x 64 block is contiguous in DDR; writing
    # 128-byte rows that lie far apart is slow.
    C = air.tensor([c.np, c.mt // 2, 2, 64, 64], i16, name="C")
    panel = lambda q, x, y: (q * C_ + x) * R_ + y
    with air.launch([range(1)], name="gemm") as launch:

        @launch.body
        def _(gl):
            # A is read from DDR once and broadcast to every column's memtile
            a_l2 = [
                air.channel("AL2%d" % h, size=[1], broadcast_shape=[C_])
                for h in range(2)
            ]
            b_l2 = air.channel("BL2", size=[C_])
            # One channel per half, broadcast to every core of the column: half h of the column's
            # B panels, then half h of each row tile of A.
            a_in = [
                air.channel("AIn%d" % h, size=[C_, 1], broadcast_shape=[C_, R_])
                for h in range(2)
            ]
            c_out = air.channel("COut", size=[C_, R_])
            c_l3 = [air.channel("CL3%d" % u, size=[C_]) for u in range(2)]
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for x in range(C_):
                        l2_a = [
                            air.alloc(
                                [c.mt, 1, c.a_half], i8, scope=seg.private(), column=x
                            )
                            for _ in range(2)
                        ]
                        l2_b = air.alloc(
                            [R_, 2, c.a_half], i8, scope=seg.private(), column=x
                        )
                        l2_c = [
                            [
                                air.alloc([64, 64], i16, scope=seg.private(), column=x)
                                for _ in range(2)
                            ]
                            for _ in range(R_)
                        ]
                        # Memtile side: fill A's halves once per group of passes, then send each
                        # half once per pass, after the same half of the pass's B panels.
                        for g in air.sequential(c.npass // c.npg):
                            for h in range(2):
                                a_l2[h].get(l2_a[h], indices=[x])
                            for q in air.sequential(c.npg):
                                b_l2.get(l2_b, indices=[x])
                                for h in range(2):
                                    # half h of the column's B panels: one transfer
                                    a_in[h].put(l2_b[:, h : h + 1, :], indices=[x, 0])
                                    a_in[h].put(l2_a[h], indices=[x, 0])
                        for q in air.sequential(c.npass):
                            for i in air.sequential(c.mt // 2):
                                for u in range(2):
                                    for y in range(R_):
                                        c_out.get(l2_c[y][u], indices=[x, y])
                                        c_l3[u].put(l2_c[y][u], indices=[x])
                        # DDR side
                        if x == 0:
                            for g in air.sequential(c.npass // c.npg):
                                for h in range(2):
                                    a_l2[h].put(A[:, h : h + 1, :], indices=[0])
                        for q in air.sequential(c.npass):
                            p0 = panel(q, x, 0)
                            b_l2.put(B[p0 : p0 + R_, :, :], indices=[x])
                        for q in air.sequential(c.npass):
                            for i in air.sequential(c.mt // 2):
                                for u in range(2):
                                    # One transfer for the blocks of all cores of the
                                    # column, in the order the memtile sends them.
                                    p0 = panel(q, x, 0)
                                    c_l3[u].get(
                                        C[p0 : p0 + R_, i : i + 1, u : u + 1, :, :],
                                        indices=[x],
                                    )

                    with air.herd(
                        [range(C_), range(R_)], name="herd", shape=(C_, R_)
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            b1 = air.alloc([c.b_panel], i8, scope=h.private())
                            # Two buffers per input channel, filled alternately for the whole
                            # GEMM (half a segment of a tile of A or of a B panel each).
                            r = [
                                [
                                    air.alloc([c.piece], i8, scope=h.private())
                                    for _ in range(2)
                                ]
                                for _ in range(2)
                            ]
                            c1 = [
                                air.alloc([64 * 64], i16, scope=h.private())
                                for _ in range(2)
                            ]
                            for qq in air.sequential(c.npass // c.pair):
                                for s in range(c.pair):
                                    k0 = (
                                        s * c.per
                                    )  # transfers before this pass (parity only)
                                    # B panels of the column's cores; this core keeps its own
                                    for y in range(R_):
                                        for sg in range(c.seg):
                                            b = (k0 + y * c.seg + sg) % 2
                                            for hh in range(2):
                                                a_in[hh].get(r[hh][b], indices=[tx, ty])
                                            load_b[sg](r[0][b], r[1][b], b1, ty == y)
                                    for i in air.sequential(c.mt // 2):
                                        for u in range(2):
                                            for sg in range(c.seg):
                                                b = (k0 + (R_ + u) * c.seg + sg) % 2
                                                for hh in range(2):
                                                    a_in[hh].get(
                                                        r[hh][b], indices=[tx, ty]
                                                    )
                                                gemm[sg](r[0][b], b1, c1[u], r[1][b])
                                            c_out.put(c1[u], indices=[tx, ty])

    return launch


# --- host side: MX packing


def mx_blocks(x, fmt):
    """f32 [..., 32 n] -> (elements [..., 32 n] as bytes, exponents [..., n] E8M0 bytes) with one exponent per 32
    values, from the largest magnitude of the block. MXINT8: an int8 has 6 fraction bits (value = q / 64 * 2^s),
    the largest magnitude in [1, 2) after scaling. MXFP8: E4M3 elements (value = q * 2^s), the largest magnitude in
    [128, 256). Values are rounded to the element type."""
    b = x.reshape(*x.shape[:-1], -1, 32).astype(np.float32)
    mx = np.abs(b).max(-1)
    e = np.where(mx > 0, np.floor(np.log2(np.maximum(mx, 1e-30))), 0).astype(np.int32)
    if fmt == "mxi":
        q = (
            np.clip(np.rint(b * np.exp2(6 - e)[..., None]), -128, 127)
            .astype(np.int8)
            .view(np.uint8)
        )
        scale = e
    else:
        q = (b * np.exp2(7 - e)[..., None]).astype(float8_e4m3fn).view(np.uint8)
        scale = e - 7
    return q.reshape(x.shape), (scale + 127).astype(np.uint8)


def mx_vectors(x, fmt):
    """[..., 128 n] f32 -> [..., n, 132] bytes: per 128 values 4 blocks of (exponent, 32 elements)"""
    q, e = mx_blocks(x, fmt)
    lead = x.shape[:-1]
    out = np.empty(lead + (x.shape[-1] // 32, 33), np.uint8)
    out[..., 0] = e
    out[..., 1:] = q.reshape(lead + (-1, 32))
    return out.reshape(lead + (-1, 132))


def pack_rows(X, nk, fmt, seg=1):
    """[R, K] -> [R / 64][2][seg][K / 64 / seg / 2][32 vectors]: vector k = rows 2k, 2k + 1 of a K chunk; half h
    of segment s (its K chunks in order) goes on input channel h"""
    R = X.shape[0]
    t = (
        X.reshape(R // 64, 32, 2, nk, 64)
        .transpose(0, 3, 1, 2, 4)
        .reshape(R // 64, seg, 2, nk // seg // 2, 32, 128)
        .transpose(0, 2, 1, 3, 4, 5)
    )
    return mx_vectors(t, fmt).reshape(R // 64, nk * CHUNK).view(np.int8)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--M", type=int, default=512)
    p.add_argument("--K", type=int, default=512)
    p.add_argument("--N", type=int, default=512)
    p.add_argument("--cols", type=int, default=1, help="herd columns (NPU3: up to 3)")
    p.add_argument("--rows", type=int, default=1, help="herd rows (NPU3: up to 4)")
    p.add_argument("--fmt", choices=("mxi", "mxf"), default="mxf")
    p.add_argument(
        "--seg", type=int, default=1, help="K segments per call (gen/mxgen.py --seg)"
    )
    p.add_argument(
        "--kernel-o",
        required=True,
        help="object with gemm_mx (gen/mxgen.py --split --prefetch)",
    )
    p.add_argument(
        "--compile-mode",
        default="compile-and-run",
        choices=["compile-and-run", "compile-only"],
    )
    p.add_argument("--perf-iters", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    c = Config(a.M, a.K, a.N, a.cols, a.rows, a.seg)
    module = build(c, os.path.abspath(a.kernel_o)).build(target="npu3")
    if a.compile_mode == "compile-only":
        from air.backend.xrt import XRTBackend

        XRTBackend(
            verbose=a.verbose,
            target_device="npu3",
            output_format="elf",
            omit_while_true_loop=False,
        ).compile(module)
        print("Compilation completed successfully!")
        return
    # Integers in [-4, 3] are exact in both formats and every partial sum is exact in f32, so the device result
    # equals the bf16 rounding of the exact product.
    rng = np.random.default_rng(0)
    A = rng.integers(-4, 4, (a.M, a.K)).astype(np.float32)
    B = rng.integers(-4, 4, (a.K, a.N)).astype(np.float32)
    ref = (
        (A.astype(np.float64) @ B.astype(np.float64))
        .astype(np.float32)
        .astype(bfloat16)
        .view(np.int16)
    )
    ref = (
        ref.reshape(a.M, c.np, 64)
        .transpose(1, 0, 2)
        .reshape(c.np, c.mt // 2, 2, 64, 64)
    )
    from air.backend.xrt_runner import XRTRunner

    runner = XRTRunner(
        verbose=a.verbose,
        omit_while_true_loop=False,
        target_device="npu3",
        output_format="elf",
        instance_name="gemm",
        n_perf_iters=a.perf_iters,
        perf_flops=(2.0 * a.M * a.K * a.N) if a.perf_iters > 0 else None,
    )
    sys.exit(
        runner.run_test(
            module,
            inputs=[
                pack_rows(A, c.nk, a.fmt, c.seg).reshape(c.mt, 2, c.a_half),
                pack_rows(B.T, c.nk, a.fmt, c.seg).reshape(c.np, 2, c.a_half),
            ],
            expected_outputs=[ref],
            rtol=0,
            atol=0,
        )
    )


if __name__ == "__main__":
    main()
