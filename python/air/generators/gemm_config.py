# (c) Copyright 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The schedule of the bfp16 x bfp16 GEMM whose microkernel `g2` generates (programming_examples/
matrix_multiplication/bfp16_generated_asm): `Config(M, K, N)` picks the C tile (tm x tn) and K step (tk) of a core of
the hm x hn herd, checks that the tiles fit L1 and the held B slices the memtile, and lays out the herd's walk over
the row and column groups (the columns' stagger, the B chunks each column loads, the runs of C it writes).
"""

import math

# C tiles (tm x tn) the generated kernel is scheduled for, in order of preference
TILES = [(64, 112), (80, 96), (64, 128), (64, 64), (64, 96)]
L1_BYTES = 63 * 1024  # a core's 64 KB data memory less its stack
MEMTILE_BYTES = 512 * 1024


class Config:
    def __init__(
        self, M, K, N, tm=None, tn=None, tk=64, hm=4, hn=8, na=2, nch=3, order="b", nb=2
    ):
        if tm is None:
            # the first tile that divides the problem and fits L1 and the memtile
            for t in TILES:
                try:
                    self.__init__(M, K, N, t[0], t[1], tk, hm, hn, na, nch, order, nb)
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
        l1 = 2 * self.a_strip + 2 * self.b_tile + 4 * self.c_tile
        assert l1 <= L1_BYTES, f"L1: {l1} B"
        held = self.kt * self.b_tile if order == "b" else nb * self.b_tile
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
