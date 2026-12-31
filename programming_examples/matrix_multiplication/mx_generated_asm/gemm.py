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

K above 1024 (MXINT8; see KConfig and build_kpass): K in passes of up to 1024, all in one launch for up to 8
passes. Per panel pass, the K passes run in turn; between them each core's partial sums stay in the column's
memtile as MXINT8 blocks and come back on the core's input stream port, after the pass's B panel. Options: a GLU
output (h = silu(gate) up), C in MXINT8 blocks, C row-major.
"""

import argparse
import copy
import os
import sys

import numpy as np
from ml_dtypes import bfloat16, float8_e4m3fn

from air import api as air
from air.api.types import i8, i16, i32
from air.api._index import coerce_index
from air.api._value import BufferSlice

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


# --- K above 1024: K passes in one launch


STACK_KP = 1024  # a core's stack: the kernels use little (the GLU epilogue 128 bytes)


class KConfig:
    """C = A B with K above 1024, MXINT8. K goes in an even number of K passes of 256 to 1024 (a pass's B panel
    fits a core's L1): the first and the last as wide as K allows (the fused GLU epilogue needs a last pass of
    1024), the rest of K spread evenly over the passes between. A pass is seg = its K / 256 kernel calls of 4 K
    chunks. Between passes a core keeps each 64 x 64 block of C as MXINT8 partial sums with one exponent per 8
    values: 64 rows of 8 x (exponent, 8 int8), PBLK bytes. N is padded with zero columns to whole panel passes of
    64 columns a core. at(k) is pass k's configuration.
    """

    KP = 1024
    PBLK = 64 * 72

    @staticmethod
    def herd(N, hmx=False):
        """cores (cols, rows) for N columns: the fewest panel passes, then the fewest cores (padding). hmx: only
        herds with an even number of rows that need no padding (build_kpass)"""
        np_ = -(-N // 64)
        return min(
            (
                (c, r)
                for c in (1, 2, 3)
                for r in (1, 2, 4)
                if not hmx or (r % 2 == 0 and np_ % (c * r) == 0)
            ),
            key=lambda cr: (-(-np_ // (cr[0] * cr[1])), cr[0] * cr[1]),
            default=(1, 2),  # (none fits: build_kpass reports what N needs)
        )

    def __init__(self, M, K, N, cols, rows):
        assert K > self.KP and K % 256 == 0, "K above 1024, a multiple of 256"
        assert M % 128 == 0, "M a multiple of 128"
        unit = 64 * cols * rows
        self.N_real, N = N, -(-N // unit) * unit
        self.M, self.K, self.N, self.cols, self.rows = M, K, N, cols, rows
        U = K // 256
        self.kp = -(-U // 4)
        self.kp += self.kp % 2
        if self.kp == 2:
            us = [U - min(4, U - 1), min(4, U - 1)]
        else:
            e = min(4, (U - (self.kp - 2)) // 2)
            r, m = U - 2 * e, self.kp - 2
            us = [e] + [r // m + (1 if i < r % m else 0) for i in range(m)] + [e]
        self.kps = [u * 256 for u in us]
        self.koffs = [sum(self.kps[:k]) for k in range(self.kp)]
        self.mt, self.np = M // 64, N // 64
        self.npass = self.np // (cols * rows)
        self.rb = (
            K * 9 // 8
        )  # bytes of a row of A as MX stores write it (9 bytes per 8 values)
        self._pass(0)
        l1 = (
            CHUNK
            + max(self.kps) // 64 * CHUNK  # the identity matrix, then B's panel
            + 4 * self.piece  # A's rings
            + 2 * 8192  # C's blocks
            + self.PBLK  # the partial sums a tile takes in
        )
        assert l1 <= 128 * 1024 - STACK_KP, f"L1: {l1} B"

    def _pass(self, k):
        """pass k's sizes: K chunks, kernel calls (segments), bytes of a row's half (hb), a kernel call's A pieces
        (the same in every pass), B's panel"""
        self.k, self.koff, kpk = k, self.koffs[k], self.kps[k]
        self.nk = kpk // 64
        self.seg = self.nk // 4
        self.hb = kpk // 2 * 9 // 8
        self.piece = self.nk // 2 * 32 * 144 // self.seg
        self.bpiece = self.nk // 2 * CHUNK // self.seg
        self.b_panel = self.nk * CHUNK

    def at(self, k):
        c = copy.copy(self)
        c._pass(k)
        return c

    def kind(self, k):
        return "first" if k == 0 else "last" if k == self.kp - 1 else "mid"

    def kgroups(self):
        """the launches: (first pass, end) of an even number of passes each, up to 8, as even as possible"""
        pairs = self.kp // 2
        ng = -(-pairs // 4)
        sizes = [2 * (pairs // ng + (1 if i < pairs % ng else 0)) for i in range(ng)]
        return [(sum(sizes[:i]), sum(sizes[: i + 1])) for i in range(ng)]


def build_kpass(
    kc, kernel_o, glu=False, rowmajor=False, hblock=False, ks=None, cmx=False, hmx=False
):
    """The K passes of one launch: per panel pass (outer loop) its K passes (inner). The partial sums of a panel
    pass stay in each column's memtile, two buffers a core (a pass reads one and writes the other), and go back to
    the core's input stream port 1, after the pass's B panel on the same port. A comes from DDR once per panel pass
    and K pass, in the order the cores read it, through a ring of two buffers per half.

    An AIE4 memtile channel's transfers run as one repeating chain of descriptors or as at most 16 tasks, so each
    channel's transfers repeat alike: A's channels carry only A, in parts of a fixed size; a channel to or from a
    core has one transfer per K pass (B, partial sums) or per part of C. That allows up to 8 K passes a launch.

    ks = (k0, k1): this launch's passes when K takes several launches (KConfig.kgroups). The partial sums go to
    DDR after pass k1 - 1 (k1 < kp) and come from DDR before pass k0 (k0 > 0), [panel pass][column][core][blocks].

    glu: the last pass writes h = silu(gate) up per 64-column panel (32 gate columns, then the 32 up columns of the
    same outputs). cmx: C in MXINT8 blocks [M / 64][N / 64][64][72], as the partial sums are written; a block of C
    is then a K chunk of A for a GEMM that takes C as its A.
    """
    C_, R_, kp = kc.cols, kc.rows, kc.kp
    k0, k1 = ks or (0, kp)
    ksel = range(k0, k1)
    n = k1 - k0
    assert n <= 8 and n % 2 == 0, "an even number of K passes a launch, up to 8"
    pdin, pdout = k0 > 0, k1 < kp  # partial sums from / to DDR
    cout = k1 == kp  # this launch writes C
    assert not (cmx and glu), "cmx: C, not h"
    # hmx: h in MXINT8, in the order a GEMM of K = N / 2 reads its A (XA), so that it can take h as its A. With N a
    # multiple of 4096 that GEMM's K passes are all 1024 wide, and each 512 columns of h are half of one pass. Padded
    # columns would become part of its K.
    assert not hmx or (
        glu and kc.rows % 2 == 0 and kc.N == kc.N_real and kc.N % 4096 == 0
    ), "hmx: GLU, even rows, N a multiple of 4096 with no padding"
    mxc = cmx and cout
    pcs = [kc.at(k) for k in range(kp)]
    kinds = [kc.kind(k) for k in range(kp)]
    pouts = lambda k: kinds[k] != "last" or mxc  # the pass writes MXINT8 blocks
    groups = []  # alike passes (kind and size): [k of the first, count]
    for k in ksel:
        if groups and (kinds[k], kc.kps[k]) == (
            kinds[groups[-1][0]],
            kc.kps[groups[-1][0]],
        ):
            groups[-1][1] += 1
        else:
            groups.append([k, 1])
    externs = {}

    def ext(name, n=0):
        if name not in externs:
            externs[name] = air.extern(
                name, link_with=kernel_o, scalars=[i32] * n, no_lock_acquires=True
            )
        return externs[name]

    # A core sends 8 KB a tile in every pass, as a core's DMA cycles through its distinct transfers: C's block, or
    # h's block (4 KB) or a block of partial sums (4.5 KB) followed by what comes after it in L1.
    OSZ = 8192
    PJ = OSZ - kc.PBLK
    PB = kc.mt * kc.PBLK  # a core's partial sums of a panel pass
    wb = 64 if glu else 128  # bytes of a row of a core's C (h) block
    hr = (
        2 if glu else 1
    )  # h: the second 4 KB of each 8 KB go to a part of the buffer not sent
    piece = kc.piece
    bps = [pc.b_panel for pc in pcs]
    boff = [sum(bps[:k]) for k in range(kp)]
    # C: nf parts a pass, nt tiles each, through two buffers
    nf = max(
        f
        for f in (8, 4, 2, 1)
        if kc.mt % f == 0 and (f == 1 or f % 2 == 0) and n - 1 + f <= 16
    )
    nt = kc.mt // nf
    ng = kc.N // (
        64 * R_
    )  # column groups: the C blocks of a column's cores side by side
    blk = 64 * R_ * wb  # a tile's C (h) of a column group
    rest = (
        2 * R_ * max(bps[k] for k in ksel)
        + 2 * R_ * (PB + PJ)
        + (R_ * PB if pdin else 0)
        + (R_ * (PB + PJ) if pdout or mxc else 0)
        + (2 * nt * (R_ * OSZ if hmx else hr * blk) if cout and not mxc else 0)
    )
    # A: a pass's half (M x 144 x its K / 256 bytes) in parts of M x 72 bytes, smaller where the memtile is short.
    # AIR's ping-pong transform makes the ring of two buffers per half four.
    PART = kc.M * 72
    while 8 * PART + rest > MEMTILE_BYTES and PART > kc.M * 9:
        PART //= 2
    assert 8 * PART + rest <= MEMTILE_BYTES, f"memtile: {8 * PART + rest} B"
    npart = [kc.M * pc.hb // PART for pc in pcs]
    NPT = kc.npass * sum(npart[k] for k in ksel)

    # A per K pass and half: [kp][2][M x hb], each [M / 64][nk / 2][64][72], a tile's K chunks in turn (a row's 72
    # bytes: 64 MXINT8 values with an exponent per 8)
    XA = air.tensor([kp, 2, kc.M * max(pc.hb for pc in pcs)], i8, name="XA")
    # B per panel, its passes in turn, each [seg][2][bpiece]
    B = air.tensor([kc.np, sum(bps)], i8, name="B")
    # C [M][N] bf16 or (not rowmajor) [M / 64][N / 64 R][64][R x 64]; h [M][N / 2] bf16 or (hblock)
    # [M / 64][N / 64 R][64][R x 32]; C in MXINT8 (cmx) [M / 64][N / 64][64][72]
    blocked = hblock if glu else not rowmajor
    rowb = kc.N * (1 if glu else 2)
    # The launch's arguments follow the order the tensors are made in: XA, B, the partial sums in, the output.
    PT_IN = air.tensor([kc.npass, C_, R_, PB], i8, name="PIN") if pdin else None
    OUT = (
        air.tensor(
            [kc.M * (kc.N * 9 // 8 if cmx else kc.N * 9 // 16 if hmx else rowb)],
            i8,
            name="H" if glu else "C",
        )
        if cout
        else None
    )
    PT_OUT = air.tensor([kc.npass, C_, R_, PB], i8, name="POUT") if pdout else None
    panel = lambda q, x, y: (q * C_ + x) * R_ + y

    with air.launch([range(1)], name="gemm") as launch:

        @launch.body
        def _(gl):
            a_l2 = [
                air.channel("AL2%d" % h, size=[1], broadcast_shape=[C_])
                for h in range(2)
            ]
            b_l2 = air.channel("BL2", size=[C_])
            p_in = air.channel(
                "PIn", size=[C_, R_], channel_type="npu_core_stream", core_port=1
            )
            a_in = [
                air.channel("AIn%d" % h, size=[C_, 1], broadcast_shape=[C_, R_])
                for h in range(2)
            ]
            c_out = air.channel("COut", size=[C_, R_])
            c_l3 = [air.channel("CL3%d" % u, size=[C_]) for u in range(2)]
            p_l2 = air.channel("PL2", size=[C_]) if pdin else None
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for x in range(C_):
                        mem = lambda shape: air.alloc(
                            shape, i8, scope=seg.private(), column=x
                        )
                        l2_a = [[mem([PART]) for _ in range(2)] for _ in range(2)]
                        # B: pass k in buffer k % 2. Four channels read each buffer; with one buffer, a channel that
                        # has sent its core's panel could take another channel's share of the lock count and send
                        # the next pass's panel before it is there.
                        l2_b = [mem([R_ * max(bps)]) for _ in range(2)]
                        # partial sums: a buffer per core, so that each buffer has one writer and one reader
                        l2_p = [[mem([PB + PJ]) for _ in range(R_)] for _ in range(2)]
                        l2_pi = [mem([PB]) for _ in range(R_)] if pdin else None
                        l2_po = (
                            [mem([PB + PJ]) for _ in range(R_)]
                            if pdout or mxc
                            else None
                        )
                        # a pass's blocks of partial sums: tile t's 8 KB at t x 4608, the bytes after the block
                        # land where the next block goes (air.api has no public way to write this view)
                        p_wr = lambda b: BufferSlice(
                            b,
                            [coerce_index(0)] * 2,
                            [kc.mt, OSZ],
                            [kc.PBLK, 1],
                            is_view=True,
                        )
                        l2_c = (
                            [mem([nt, hr, 64, R_ * wb]) for _ in range(2)]
                            if cout and not mxc and not hmx
                            else None
                        )
                        # hmx: a buffer per K chunk of h (64 h columns: cores 2c and 2c + 1), each core's 8 KB
                        # whole, its h rows (36 bytes in MXINT8) first, so that each buffer is filled by two
                        # cores and read out in one transfer.
                        l2_h = (
                            [
                                [mem([nt, 2, OSZ]) for _ in range(R_ // 2)]
                                for _ in range(2)
                            ]
                            if hmx
                            else None
                        )
                        # a K chunk of a part: [tile][64 rows][2 cores][36 bytes]
                        h_chunk = lambda b: BufferSlice(
                            b,
                            [coerce_index(0)] * 4,
                            [nt, 64, 2, 36],
                            [2 * OSZ, 36, OSZ, 1],
                            is_view=True,
                        )
                        for j in air.sequential(NPT // 2):
                            for w in range(2):
                                for h2 in range(2):
                                    a_l2[h2].get(l2_a[h2][w], indices=[x])
                                    a_in[h2].put(l2_a[h2][w], indices=[x, 0])
                        for q in air.sequential(kc.npass):
                            for y in range(R_ if pdin else 0):
                                p_l2.get(l2_pi[y], indices=[x])
                            for i, k in enumerate(ksel):
                                pin, pout = kinds[k] != "first", pouts(k)
                                bv = l2_b[i % 2][0 : R_ * bps[k]]
                                b_l2.get(bv, indices=[x])
                                for y in range(R_):
                                    p_in.put(
                                        bv[y * bps[k] : (y + 1) * bps[k]],
                                        indices=[x, y],
                                    )
                                for y in range(R_ if pin else 0):
                                    p_in.put(
                                        l2_pi[y] if i == 0 else l2_p[i % 2][y][0:PB],
                                        indices=[x, y],
                                    )
                                # the launch's last pass hands its blocks to DDR when another launch follows, or
                                # when they are C (cmx)
                                last_out = (pdout or mxc) and i == n - 1
                                for y in range(R_ if pout else 0):
                                    c_out.get(
                                        p_wr(
                                            l2_po[y]
                                            if last_out
                                            else l2_p[(i + 1) % 2][y]
                                        ),
                                        indices=[x, y],
                                    )
                                for y in range(R_ if last_out else 0):
                                    c_l3[y % 2].put(l2_po[y][0:PB], indices=[x])
                                for f in range(0 if pout else nf):
                                    for y in range(R_):
                                        c_out.get(
                                            (
                                                l2_h[f % 2][y // 2][
                                                    :, y % 2 : y % 2 + 1, :
                                                ]
                                                if hmx
                                                else l2_c[f % 2][
                                                    :, :, :, y * wb : (y + 1) * wb
                                                ]
                                            ),
                                            indices=[x, y],
                                        )
                                    # each part read right after it is written: AIR pairs the locks in this order
                                    if hmx:
                                        for c in range(R_ // 2):
                                            c_l3[f % 2].put(
                                                h_chunk(l2_h[f % 2][c]), indices=[x]
                                            )
                                    else:
                                        c_l3[f % 2].put(
                                            l2_c[f % 2][:, 0:1, :, :], indices=[x]
                                        )
                        # DDR side, the panel passes unrolled (a loop with several transfers on one channel is not
                        # kept in order). A (x == 0: a broadcast to every column) and the column's B panels per K
                        # pass; the panel pass's output after its reads, so that it does not hold a shim
                        # descriptor the reads need.
                        for q in range(kc.npass):
                            for y in range(R_ if pdin else 0):
                                p_l2.put(
                                    PT_IN[q : q + 1, x : x + 1, y : y + 1, :],
                                    indices=[x],
                                )
                            for k in ksel:
                                pc = pcs[k]
                                if x == 0:
                                    for h2 in range(2):
                                        a_l2[h2].put(
                                            XA[
                                                k : k + 1, h2 : h2 + 1, 0 : kc.M * pc.hb
                                            ],
                                            indices=[0],
                                        )
                                p0 = panel(q, x, 0)
                                b_l2.put(
                                    B[p0 : p0 + R_, boff[k] : boff[k] + bps[k]],
                                    indices=[x],
                                )
                            for y in range(R_ if pdout else 0):
                                c_l3[y % 2].get(
                                    PT_OUT[q : q + 1, x : x + 1, y : y + 1, :],
                                    indices=[x],
                                )
                            for y in range(R_ if mxc else 0):
                                p = panel(q, x, y)
                                c_l3[y % 2].get(
                                    OUT.reshape(kc.mt, kc.np, kc.PBLK)[:, p : p + 1, :],
                                    indices=[x],
                                )
                            # C (h): each channel's parts f = u, u + 2, ...
                            cb = q * C_ + x
                            for u in range(2 if cout and not mxc else 0):
                                if hmx:
                                    # the column's K chunks j0 .. j0 + R / 2 - 1 of the next GEMM's A, a part's
                                    # chunks in turn, each over the part's tiles
                                    j0 = cb * R_ // 2
                                    V = OUT.reshape(
                                        kc.N // 1024, nf // 2, 2, nt, 8, 4608
                                    )[
                                        j0 // 8 : j0 // 8 + 1,
                                        :,
                                        u : u + 1,
                                        :,
                                        j0 % 8 : j0 % 8 + R_ // 2,
                                        :,
                                    ].transpose(
                                        0, 1, 2, 4, 3, 5
                                    )
                                elif blocked:
                                    V = OUT.reshape(nf // 2, 2, nt, ng, blk)[
                                        :, u : u + 1, :, cb : cb + 1, :
                                    ]
                                else:
                                    V = OUT.reshape(nf // 2, 2, nt * 64, rowb)[
                                        :,
                                        u : u + 1,
                                        :,
                                        cb * R_ * wb : (cb + 1) * R_ * wb,
                                    ]
                                c_l3[u].get(V, indices=[x])

                    with air.herd(
                        [range(C_), range(R_)],
                        name="herd",
                        shape=(C_, R_),
                        stack_size=STACK_KP,
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            # B's buffer: the identity matrix (gemm_mx_inj, gemm_mx_s0i), then the panel
                            b1 = air.alloc([CHUNK + max(bps)], i8, scope=h.private())
                            # A's rings, the two buffers of a ring in different banks: the DMA fills one while
                            # the kernel reads the other
                            BANK = (3, 2)
                            r0 = [
                                air.alloc(
                                    [piece], i8, scope=h.private(), mem_bank=BANK[w]
                                )
                                for w in range(2)
                            ]
                            r1 = [
                                air.alloc(
                                    [piece], i8, scope=h.private(), mem_bank=BANK[w]
                                )
                                for w in range(2)
                            ]
                            rp = air.alloc([kc.PBLK], i8, scope=h.private())
                            ps = p_in.stream([tx, ty])
                            c1 = [
                                air.alloc(
                                    [OSZ],
                                    i8,
                                    scope=h.private(),
                                    mem_bank=BANK[0] if w == 0 and glu else None,
                                )
                                for w in range(2)
                            ]
                            ext("gemm_mx_ident")(b1)
                            poff = CHUNK
                            inj = ext("gemm_mx_inj", 2)
                            p_recv = ext("gemm_mx_p_recv")
                            b_recv = ext("gemm_mx_b_recv", 2)
                            prime = ext("gemm_mx_prime_o", 1)
                            glu_epi = ext("gemm_mx_glu") if glu else None
                            h2mx = ext("gemm_mx_h2mx") if hmx else None

                            def one_pass(k):
                                pc = pcs[k]
                                pin, pout = kinds[k] != "first", pouts(k)
                                S, nk = pc.seg, pc.nk
                                # where B restarts after a tile, and the chunk staged first: the identity when
                                # partial sums come in, else the panel
                                rs = 0 if pin else poff

                                def seg_kernel(s):
                                    if S == 1:
                                        return "gemm_mx_s0%sl%s" % (
                                            "a" if pin else "",
                                            "x" if pout else "",
                                        )
                                    if s == 0:
                                        return "gemm_mx_s0a" if pin else "gemm_mx_s0"
                                    if s == S - 1:
                                        return "gemm_mx_s3x" if pout else "gemm_mx_s3"
                                    return "gemm_mx_s1"

                                gemm = [ext(seg_kernel(s), 2) for s in range(S)]
                                # The GLU epilogue of a tile runs inside the next tile's kernel calls. Its tile
                                # loop has mt / 2 - 1 trips; Peano unrolls a short one, which overflows program
                                # memory beside three kinds of passes.
                                fuse = (
                                    glu
                                    and not pout
                                    and S == 4
                                    and not (kc.mt <= 8 and len(groups) >= 3)
                                )
                                gemm_e = (
                                    [
                                        ext(
                                            "gemm_mx_s%d%se"
                                            % (s, "a" if s == 0 else ""),
                                            2,
                                        )
                                        for s in range(S)
                                    ]
                                    if fuse
                                    else None
                                )
                                b_recv(b1, ps, pc.b_panel, poff)
                                prime(b1, rs)
                                # the partial sums go in with the first segment (gemm_mx_s0i), except with one
                                # segment or the fused GLU epilogue (gemm_mx_inj, then the segment)
                                inj1 = pin and S > 1 and not fuse
                                s0i = ext("gemm_mx_s0i", 2) if inj1 else None

                                def tile(u, prev=None):
                                    if pin:
                                        p_recv(rp, ps)
                                        if not inj1:
                                            inj(rp, b1, 1, 0)
                                    for sg in range(S):
                                        b = (u * S + sg) % 2
                                        a_in[0].get(r0[b], indices=[tx, ty])
                                        a_in[1].get(r1[b], indices=[tx, ty])
                                        skip = (
                                            poff // CHUNK + sg * nk // S + 1
                                        ) * CHUNK
                                        # only the last segment writes C: the others take the previous tile's
                                        # block there (the GLU epilogue)
                                        cs = (
                                            c1[u]
                                            if prev is None or sg == S - 1
                                            else c1[prev]
                                        )
                                        if inj1 and sg == 0:
                                            s0i(rp, b1, cs, r1[b], r0[b], poff, rs)
                                        elif prev is None or b == prev:
                                            gemm[sg](r0[b], b1, cs, r1[b], skip, rs)
                                        else:
                                            gemm_e[sg](
                                                r0[b], b1, cs, r1[b], c1[prev], skip, rs
                                            )
                                    if prev is not None:
                                        if hmx:
                                            h2mx(c1[prev])
                                        c_out.put(c1[prev], indices=[tx, ty])
                                    elif not fuse:
                                        if glu and not pout:
                                            glu_epi(c1[u], c1[u])
                                            if hmx:
                                                h2mx(c1[u])
                                        c_out.put(c1[u], indices=[tx, ty])

                                if fuse:
                                    tile(0)
                                    if kc.mt > 2:
                                        for i in air.sequential(kc.mt // 2 - 1):
                                            tile(1, 0)
                                            tile(0, 1)
                                    tile(1, 0)
                                    glu_epi(c1[1], c1[1])
                                    if hmx:
                                        h2mx(c1[1])
                                    c_out.put(c1[1], indices=[tx, ty])
                                else:
                                    for i in air.sequential(kc.mt // 2):
                                        for u in range(2):
                                            tile(u)

                            for q in air.sequential(kc.npass):
                                for g0, gn in groups:
                                    if gn > 1:
                                        for _ in air.sequential(gn):
                                            one_pass(g0)
                                    else:
                                        one_pass(g0)

    return launch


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


def mx_store_rows(x):
    """x [M][K] f32 -> (bytes [M][K / 8 x 9] as MX stores write a row: per 8 values an exponent byte and 8 int8,
    value = q / 64 * 2^(e - 127); the values those bytes hold)"""
    b = x.reshape(x.shape[0], -1, 8).astype(np.float64)
    mxv = np.abs(b).max(-1, keepdims=True)
    e = np.where(mxv > 0, np.floor(np.log2(np.maximum(mxv, 1e-30))), -127).astype(
        np.int32
    )
    q = np.clip(np.rint(b * np.exp2(6.0 - e)), -128, 127)
    out = np.empty(b.shape[:2] + (9,), np.uint8)
    out[..., 0] = (e[..., 0] + 127).astype(np.uint8)
    out[..., 1:] = q.astype(np.int8).view(np.uint8)
    vals = (q / 64 * np.exp2(e.astype(np.float64))).reshape(x.shape)
    return out.reshape(x.shape[0], -1).view(np.int8), vals.astype(np.float32)


def mx_round8(x):
    """x [M, N] rounded as a block of partial sums stores it (per 8 values of a row an exponent from the largest
    magnitude, int8 q / 64 * 2^e); returns (the values, the step of each value's group)
    """
    b = x.reshape(x.shape[0], -1, 8)
    mxv = np.abs(b).max(-1, keepdims=True)
    e = np.floor(np.log2(np.maximum(mxv, 1e-30)))
    q = np.clip(np.rint(b * np.exp2(6.0 - e)), -128, 127)
    step = np.broadcast_to(np.exp2(e - 6), b.shape)
    return (q * np.exp2(e - 6)).reshape(x.shape), step.reshape(x.shape)


def deq_mx(x):
    """the values the hardware multiplies: x quantized to MXINT8 along its last axis"""
    q, e = mx_blocks(x, "mxi")
    b = q.view(np.int8).astype(np.float64).reshape(*x.shape[:-1], -1, 32) / 64
    return (b * np.exp2(e.astype(np.float64) - 127)[..., None]).reshape(x.shape)


def _where(what, bad, kc):
    """where wrong values are: by core (column x, row y), panel pass, tile, row in the tile"""
    if not bad.any():
        return
    r, n = np.nonzero(bad)
    panel = n // 64
    q, x, y = panel // (kc.cols * kc.rows), panel // kc.rows % kc.cols, panel % kc.rows
    for name, v in (
        ("core x,y", x * 10 + y),
        ("pass", q),
        ("tile", r // 64),
        ("row", r % 64),
    ):
        u, c = np.unique(v, return_counts=True)
        print(
            f"{what} by {name}: "
            + " ".join(f"{a}:{b}" for a, b in list(zip(u, c))[:16])
        )


def check_kpass(a, kc, out, acc, slack):
    """The output against the model acc (f64 [M, N], with the partial sums rounded as the device rounds them);
    slack [M, N]: how far a value may be off where the model's rounding of the partial sums can differ from the
    device's by a step. Returns the count of wrong values."""
    if a.cmx:
        # [M / 64][N / 64][64 rows][8 x (exponent, 8 int8)]; the model's sum rounded the same way
        g = out.view(np.uint8).reshape(kc.mt, kc.np, 64, 8, 9)
        v = (
            g[..., 1:].view(np.int8).astype(np.float64)
            / 64
            * np.exp2(g[..., :1].astype(np.float64) - 127)
        )
        c = v.reshape(kc.mt, kc.np, 64, 64).transpose(0, 2, 1, 3).reshape(a.M, kc.N)
        ref, step = mx_round8(acc)
        err = np.abs(c - ref)
        bad = err > 1.01 * (slack + step) + 1e-9
        what = "C (MXINT8)"
    elif a.glu:
        # h = bf16(bf16(silu(g)) u) per panel, g and u C rounded to bf16; silu' is at most 1.1
        g = (
            acc.astype(np.float32)
            .astype(bfloat16)
            .astype(np.float32)
            .reshape(a.M, -1, 2, 32)
        )
        sl = slack.reshape(a.M, -1, 2, 32)
        sg = (
            (g[:, :, 0] / (1 + np.exp(-g[:, :, 0]))).astype(bfloat16).astype(np.float32)
        )
        ref = (sg * g[:, :, 1]).astype(bfloat16).astype(np.float32).reshape(a.M, -1)
        dh = (
            1.1 * sl[:, :, 0] * np.abs(g[:, :, 1]) + np.abs(sg) * sl[:, :, 1]
        ).reshape(a.M, -1)
        if a.hmx:
            # [K2 / 512][M / 64][8][64 rows][8 x (exponent, 8 int8)], K2 = N / 2
            g8 = out.view(np.uint8).reshape(kc.N // 1024, kc.mt, 8, 64, 8, 9)
            v = (
                g8[..., 1:].view(np.int8).astype(np.float64)
                / 64
                * np.exp2(g8[..., :1].astype(np.float64) - 127)
            )
            c = v.transpose(1, 3, 0, 2, 4, 5).reshape(a.M, kc.N // 2)
            # each value within half an MX step of the bf16 h it comes from
            dh = dh + np.exp2(g8[..., 0].astype(np.float64) - 134).repeat(
                8, -1
            ).transpose(1, 3, 0, 2, 4).reshape(a.M, kc.N // 2)
        else:
            c = out.view(np.uint16).view(bfloat16).astype(np.float32)
        if a.hblock and not a.hmx:
            c = c.reshape(kc.mt, kc.N // (64 * kc.rows), 64, 32 * kc.rows).transpose(
                0, 2, 1, 3
            )
        c = c.reshape(a.M, -1)
        err = np.abs(c - ref)
        bad = err > np.abs(ref) * 2**-6 + 1e-3 * np.abs(ref).max() + 1.01 * dh
        what = "h (MXINT8)" if a.hmx else "h"
    else:
        c = out.view(np.uint16).view(bfloat16).astype(np.float32)
        if a.rowmajor:
            c = c.reshape(a.M, kc.N)
        else:
            c = (
                c.reshape(kc.mt, kc.N // (64 * kc.rows), 64, 64 * kc.rows)
                .transpose(0, 2, 1, 3)
                .reshape(a.M, kc.N)
            )
        ref = acc.astype(np.float32).astype(bfloat16).astype(np.float32)
        err = np.abs(c - ref)
        bad = err > np.abs(ref) * 2**-7 + 1e-6 * np.abs(acc).max() + 1.01 * slack
        what = "C"
    bad |= ~np.isfinite(c)  # (a NaN compares false with any tolerance)
    # (h has a column per gate / up pair: report where by C's columns)
    _where("  " + what, bad.repeat(2, 1) if a.glu and not a.cmx else bad, kc)
    print(
        f"{what}: {bad.sum()} of {bad.size} off the model; max err / max {err.max() / np.abs(ref).max():.2e}"
    )
    return int(bad.sum())


def run_kpass(a, kc):
    """Compile the K passes as one launch, or as one launch per group of passes (each in a directory g<i>), run
    them in turn and check the output against a model that rounds the partial sums as the device does.
    """
    from air.backend.xrt import XRTBackend

    kgs = kc.kgroups()
    top = os.getcwd()
    runs = []
    for g, ks in enumerate(kgs):
        launch = build_kpass(
            kc,
            os.path.abspath(a.kernel_o),
            a.glu,
            a.rowmajor,
            a.hblock,
            ks=ks,
            cmx=a.cmx,
            hmx=a.hmx,
        )
        if len(kgs) > 1:
            os.makedirs("g%d" % g, exist_ok=True)
            os.chdir("g%d" % g)
        be = XRTBackend(
            verbose=a.verbose,
            target_device="npu3",
            output_format="elf",
            omit_while_true_loop=False,
        )
        if a.compile_mode == "compile-only":
            be.compile(launch.build(target="npu3"))
        else:
            runs.append((be, be.compile_and_load(launch.build(target="npu3"))))
        os.chdir(top)
    if a.compile_mode == "compile-only":
        print("Compilation completed successfully!")
        return 0
    rng = np.random.default_rng(0)
    A = rng.standard_normal((a.M, a.K)).astype(np.float32)
    B = np.zeros((a.K, kc.N), np.float32)  # (zero columns pad N)
    B[:, : a.N] = rng.standard_normal((a.K, a.N))
    XA, Aq = mx_store_rows(A)
    acc, slack, bbs = np.zeros((a.M, kc.N)), np.zeros((a.M, kc.N)), []
    for k in range(kc.kp):
        pc = kc.at(k)
        S, nk, KP, k0 = pc.seg, pc.nk, kc.kps[k], kc.koffs[k]
        Ak, Bk = Aq[:, k0 : k0 + KP], B[k0 : k0 + KP, :]
        # a kernel call's K chunks: 2 of half 0 (input channel 0), then 2 of half 1; B's panel in the same order
        order = [
            h * nk // 2 + 2 * sg + j
            for sg in range(S)
            for h in range(2)
            for j in range(2)
        ]
        Bt = Bk.T.reshape(kc.N, nk, 64)[:, order, :].reshape(kc.N, KP)
        pb = pack_rows(Bt, nk, "mxi", S).reshape(kc.np, 2, S, pc.bpiece)
        bbs.append(np.ascontiguousarray(pb.transpose(0, 2, 1, 3)).reshape(kc.np, -1))
        acc = acc + Ak.astype(np.float64) @ deq_mx(Bk.T).T
        if k < kc.kp - 1:
            acc, step = mx_round8(acc)
            slack += step
    # A per K pass and half, tiles in turn, a tile's K chunks in turn
    hbm = max(kc.at(k).hb for k in range(kc.kp))
    xa = np.zeros((kc.kp, 2, kc.M * hbm), np.int8)
    for k in range(kc.kp):
        hb, c0 = kc.at(k).hb, kc.koffs[k] * 9 // 8
        for h2 in range(2):
            t = XA[:, c0 + h2 * hb : c0 + (h2 + 1) * hb].reshape(
                kc.mt, 64, hb // 72, 72
            )
            xa[k, h2, : kc.M * hb] = t.transpose(0, 2, 1, 3).reshape(-1)
    bcat = np.ascontiguousarray(np.concatenate(bbs, 1))
    nout = (
        kc.M * kc.N * 9 // 8
        if a.cmx
        else kc.M * kc.N * 9 // 16 if a.hmx else kc.M * kc.N * (1 if a.glu else 2)
    )
    pt = None  # the partial sums between launches
    for g, (be, f) in enumerate(runs):
        last = g == len(runs) - 1
        out = np.zeros(
            nout if last else kc.npass * kc.cols * kc.rows * kc.mt * kc.PBLK, np.int8
        )
        res = f(xa, bcat, *([] if pt is None else [pt]), out)
        pt = np.asarray(res[-1]).view(np.int8).copy()
    for be, _ in runs:
        be.unload()
    bad = check_kpass(a, kc, pt, acc, slack)
    if bad == 0:
        print("PASS!")
    return 0 if bad == 0 else 1


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--M", type=int, default=512)
    p.add_argument("--K", type=int, default=512)
    p.add_argument("--N", type=int, default=512)
    p.add_argument(
        "--cols",
        type=int,
        default=1,
        help="herd columns (NPU3: up to 3; K passes: 0 = by N)",
    )
    p.add_argument(
        "--rows",
        type=int,
        default=1,
        help="herd rows (NPU3: up to 4; K passes: 0 = by N)",
    )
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
    p.add_argument(
        "--glu",
        action="store_true",
        help="K passes: h = silu(gate) up per 64-column panel (32 gate columns, then 32 up columns)",
    )
    p.add_argument(
        "--hblock",
        action="store_true",
        help="with --glu: h in blocks [M / 64][N / 64 R][64][R x 32] instead of row-major",
    )
    p.add_argument(
        "--rowmajor",
        action="store_true",
        help="K passes: C row-major instead of in blocks [M / 64][N / 64 R][64][R x 64]",
    )
    p.add_argument(
        "--cmx",
        action="store_true",
        help="K passes: C in MXINT8 blocks [M / 64][N / 64][64][72] instead of bf16",
    )
    p.add_argument(
        "--hmx",
        action="store_true",
        help="with --glu: h in MXINT8, in the A order of a GEMM with K = N / 2 ([K / 512][M / 64][8][64][72])",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    if a.K > KConfig.KP or a.glu or a.cmx:
        # K passes (MXINT8); --cols 0 --rows 0: the herd by N
        assert a.fmt == "mxi", "K passes: MXINT8 (--fmt mxi)"
        cols, rows = (a.cols, a.rows) if a.cols and a.rows else KConfig.herd(a.N, a.hmx)
        sys.exit(run_kpass(a, KConfig(a.M, a.K, a.N, cols, rows)))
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
