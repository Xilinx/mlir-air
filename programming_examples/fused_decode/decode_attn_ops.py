# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The decode attention's arithmetic on air.api: one CU's query heads against
one 16-key block at a time, flash style. A CU has KV kv heads of HG head
slots each, ROWS = KV * HG rows in all (eight, or four), of which the first
HEADS of each kv head are real. Layouts:
  q    [DH / 8][rows][8]
  k    [kv head][DH / 8][key half][8 keys][8]   (as streamed)
  v    [key half][kv head][DH / 8][8 keys][8]   (as streamed)
  s    [key half][rows][8 keys] scores, then the rows' corrections, bf16
  m    [rows], repeated to 16                   running max
  y    [DH / 8][rows][8] f32                    output sum
  l    [rows][8] f32, a row's lanes equal       softmax denominator
  o    [DH / 8][o_rows][8]: the rows, or the real ones packed
Every block product is a bfp16 one, but native's q k."""

import contextlib

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16, i32

KEYS = 16
# the RTP word: the context length below bit 20, a sliding window in units of
# 16 keys above it
L_BITS = 20
# the largest finite bf16, negated: a masked score
LOWEST = -3.3895313892515355e38
# exp_hw's bf16 constants: log2(e) as two parts, and the quadratic that
# corrects the exp2's mantissa
EXP_CONSTANTS = (1.4453125, -0.00262451171875, -0.66796875, 0.2255859375, 1.4375)
# seeded, the dh tiles each block product takes; otherwise every tile's
# product is taken in one straight run
SEEDED_TILES = 2


def o_rows(kv, hg, heads):
    """The rows of o: every row, or with more than one kv head and padding,
    the real ones packed. One kv head's padding is left for o's reader to
    skip."""
    return kv * hg if kv == 1 or heads == hg else kv * heads


class Scratch:
    """A core's temporaries and constants for one model's head geometry, for
    the qk core, the kv core, or both.

    scale is the bf16 attention scale. seeded accumulates each block's
    product onto y, rather than adding it to y after; scalar_l updates the
    denominator one row at a time, in scalar arithmetic. split keeps the
    scores as bf16 pairs; native takes q k in bf16 products rather than
    bfp16 ones."""

    def __init__(
        self,
        scope,
        dh,
        kv,
        hg,
        heads,
        scale,
        seeded=False,
        scalar_l=False,
        split=False,
        native=False,
        reduce_l=False,
        window=False,
        parts=1,
        role="both",
    ):
        self.dh, self.kv, self.hg, self.heads = dh, kv, hg, heads
        self.rows = rows = kv * hg
        self.sn = sn = KEYS * rows
        self.scale, self.seeded, self.scalar_l = scale, seeded, scalar_l
        self.split, self.native, self.reduce_l = split, native, reduce_l
        self.window, self.parts = window, parts > 1
        # the real rows
        self.real = [g * hg + h for g in range(kv) for h in range(heads)]
        self.o_rows = o_rows(kv, hg, heads)
        # s's size: the scores and corrections, and with parts the running max,
        # in whole 64-lane runs
        self.ssz = (sn + 16 + 63) // 64 * 64

        def buf(n, dtype, width):
            return air.alloc([n], dtype, scope=scope, vector=width)

        if role in ("qk", "both"):
            # exp_hw's constants and exp2 results, 32 lanes wide and 16
            self.k = {w: buf(len(EXP_CONSTANTS) * w, bf16, w) for w in (16, 32)}
            for w, kb in self.k.items():
                for i, v in enumerate(EXP_CONSTANTS):
                    kb[i * w : i * w + w] = v
            self.eb = {32: buf(sn, bf16, 32), 16: buf(16, bf16, 16)}
            keys = buf(16, bf16, 16)
            keys[0:1] = 1.0
            for n in (1, 2, 4, 8):
                keys[n : 2 * n] = keys[0:n] + float(n)
            # per score lane [key half][row][key]: the key + 1, and the row's
            # kv head
            self.pos = buf(sn, bf16, 32)
            for half in range(2):
                at = half * rows * 8
                self.pos[at : at + rows * 8].reshape(rows, 8)[...] = (
                    keys[half * 8 : half * 8 + 8].reshape(1, 8).broadcast_to(rows, 8)
                )
            if kv > 1:
                self.head = buf(sn, bf16, 32)
                ops.fill(self.head, 0.0)
                for g in range(1, kv):
                    for half in range(2):
                        at = (half * rows + g * hg) * 8
                        self.head[at : at + hg * 8] = float(g)
            self.vi = buf(32, i16, 32)
            self.valid = buf(32, bf16, 32)
            if window:
                self.valid_lo = buf(32, bf16, 32)
            self.acc = buf(sn, f32, 32)
            if native:
                self.acc2 = buf(sn, f32, 32)
            # the block's scores, then their offsets from the max; s as made
            self.sv = buf(sn, bf16, 32)
            self.simg = buf(self.ssz, bf16, 32)
            self.e = buf(sn, bf16, 32)
            self.mx = buf(8 * rows, bf16, 32)
            # per lane of a row pair: which of the two rows it holds
            self.pair = buf(16, bf16, 16)
            ops.fill(self.pair, 0.0)
            self.pair[8:16] = 1.0
            # a padding row's max stays 0
            self.rmax = buf(16, bf16, 16)
            ops.fill(self.rmax, 0.0)
            if split:
                self.lo = buf(sn, bf16, 32)
                self.rmax2 = buf(16, bf16, 16)
                ops.fill(self.rmax2, 0.0)
                self.dm, self.nh, self.nl = (buf(16, bf16, 16) for _ in range(3))
                self.lmb = buf(8 * rows, bf16, 32)
            self.vm = buf(16, bf16, 16)
            self.vmb = buf(8 * rows, bf16, 32)
            self.ec = buf(16, bf16, 16)
        if window:
            self.lob = buf(16, i32, 16)
        if role in ("kv", "both") and parts > 1:
            self.tail = buf(16, f32, 16)
            ops.fill(self.tail, 0.0)
        if role == "merge":
            self.k = {16: buf(len(EXP_CONSTANTS) * 16, bf16, 16)}
            for i, v in enumerate(EXP_CONSTANTS):
                self.k[16][i * 16 : i * 16 + 16] = v
            self.eb = {16: buf(16, bf16, 16)}
            self.t0, self.t1, self.a = (buf(n, f32, 16) for n in (16, 16, 48))
            self.bits = buf(16, i32, 16)
            self.m0, self.m1, self.ec, self.e0, self.e1, self.w0, self.w1 = (
                buf(16, bf16, 16) for _ in range(7)
            )
            self.w0b, self.w1b = (buf(8 * rows, bf16, 32) for _ in range(2))
        if role in ("kv", "both"):
            # s as read
            self.sl = buf(self.ssz, bf16, 32)
            self.ones = buf(128, bf16, 32)
            ops.fill(self.ones, 1.0)
            self.sums = buf(8 * rows, f32, 32)
            self.c2 = buf(16, f32, 16)
            self.corrb = buf(8 * rows, bf16, 32)
            if not seeded:
                self.t = buf(8 * rows * kv, f32, 32)
            if reduce_l:
                self.rs = buf(8 * rows, f32, 32)
                self.rm = buf(16, f32, 16)
                # per row of a pair: all ones on its eight lanes, else zero
                self.keep = buf(32, i32, 16)
                ops.fill(self.keep, 0)
                self.keep[0:8] = -1
                self.keep[24:32] = -1
            self.off = buf(16, i32, 16)
            self.moved = buf(16, i32, 16)
            self.inv = buf(16, bf16, 16)
            self.invb = buf(8 * rows, bf16, 32)
            if self.o_rows < rows:
                self.op = buf(dh * rows, bf16, 32)


def exp_hw(dst, x, sc, n):
    """dst = e^x over n lanes, as the kernels' exp_hw: the core's exp2 of
    x log2(e), its mantissa scaled by a quadratic fit of 2^f / (1 + f), and
    exactly 1 at x = 0."""
    w = min(n, 32)
    eb = sc.eb[w]

    def kc(i):
        return ops.cast(sc.k[w][i * w : i * w + w], f32)

    hi, lo, c0, c1, c2 = (kc(i) for i in range(5))
    for c in range(0, n, w):
        xf = ops.cast(x[c : c + w], f32)
        eb[c : c + w] = ops.cast(ops.exp2(ops.fma(xf, lo, xf * hi)), bf16)
    for c in range(0, n, w):
        e = eb[c : c + w]
        mant = ops.cast(ops.bitcast((ops.bitcast(e, i16) & 0x007F) | 0x3F80, bf16), f32)
        q = ops.cast(ops.cast(ops.fma(mant, c1, c0), bf16), f32)
        q = ops.cast(ops.fma(q, mant, c2), bf16)
        dst[c : c + w] = ops.select(
            ops.equal(x[c : c + w], 0.0),
            1.0,
            ops.cast(ops.cast(e, f32) * ops.cast(q, f32), bf16),
        )


def _in_reach(sc, ch, x, other):
    """x on the 32 score lanes at ch whose key is in reach, other elsewhere."""
    pos = sc.pos[ch : ch + 32]
    x = ops.select(pos <= sc.valid[:], x, other)
    if sc.window:
        x = ops.select(pos > sc.valid_lo[:], x, other)
    return x


def qk_reset(m, sc):
    """The running max of a new query."""
    m[0:16] = LOWEST
    if sc.split:
        m[16:32] = 0.0


def _row_max(sc, x, dst):
    """Each real row's max over the valid keys of x, a [key half][row][key]
    expression of the lane offset, into dst; repeated to 16 lanes."""
    rows, half = sc.rows, sc.sn // 2

    def masked(ch):
        return _in_reach(sc, ch, x(ch), LOWEST)

    for ch in range(0, half, 32):
        sc.mx[ch : ch + 32] = ops.maximum(masked(ch), masked(half + ch))
    # from the row's pair of rows' sixteen lanes
    for r in sc.real:
        at = r // 2 * 16
        dst[r : r + 1] = ops.reduce_max(
            ops.select(ops.equal(sc.pair[:], float(r % 2)), sc.mx[at : at + 16], LOWEST)
        )
    return dst[0:rows].reshape(1, rows).broadcast_to(16 // rows, rows)


def _rows8(x16, sc):
    """A 16-lane per-row value as [rows][8]."""
    return x16[0 : sc.rows].reshape(sc.rows, 1).broadcast_to(sc.rows, 8)


def _sub(a, b):
    return ops.cast(ops.cast(a, f32) - ops.cast(b, f32), bf16)


def _add(a, b):
    return ops.cast(ops.cast(a, f32) + ops.cast(b, f32), bf16)


def _scaled(x, sc):
    return ops.cast(ops.cast(x, f32) * sc.scale, bf16)


@contextlib.contextmanager
def _block(sc, blk, rtp, first):
    """The body of block blk, run if it holds a key in reach: below the
    length, and with a window not wholly before it. first(), the state's
    reset, runs at the first block in reach. Yields the length and the first
    key in reach, or None without a window."""
    with contextlib.ExitStack() as stack:
        if sc.window:
            length = rtp % (1 << L_BITS)
            w = rtp // (1 << L_BITS) * KEYS
            sc.lob[:] = 0
            with ops.switch(w > 0):
                with ops.switch(length > w):
                    sc.lob[:] = length - w
            lo = sc.lob[0].as_index()
            if first is not None:
                with ops.switch(lo - blk * KEYS + 1 > 0):
                    with ops.switch(blk * KEYS + KEYS - lo > 0):
                        first()
            stack.enter_context(ops.switch(blk * KEYS + KEYS - lo > 0))
        else:
            length, lo = rtp, None
            if first is not None:
                with ops.switch(blk < 1):
                    first()
        stack.enter_context(ops.switch(length - blk * KEYS > 0))
        yield length, lo


def qk_blk(q, k, m, s, blk, rtp, sc):
    """Block blk's scores against the queries, then the online softmax step:
    s = exp(score - running max) over the valid keys, the running max m and
    the corrections exp(old max - new max) behind the scores. A block past
    the context is skipped.

    With split the scores are not rounded before the max comes off: each is
    kept as a bf16 pair hi + lo, the running max is the pair (m[0:16],
    m[16:32]) of the largest hi + lo, and the scale is taken after the
    subtraction."""
    dh, kv, rows, sn = sc.dh, sc.kv, sc.rows, sc.sn
    half = sn // 2

    def first():
        qk_reset(m, sc)

    with _block(sc, blk, rtp, None if sc.parts else first) as (length, lo):
        # the keys in reach: key + 1 at most valid, and with a window above
        # valid_lo
        sc.vi[:] = KEYS
        with ops.switch(length - blk * KEYS < KEYS):
            sc.vi[:] = length - blk * KEYS
        sc.valid[:] = ops.cast(sc.vi[:], bf16)
        if lo is not None:
            sc.vi[:] = 0
            with ops.switch(lo - blk * KEYS > 0):
                sc.vi[:] = lo - blk * KEYS
            sc.valid_lo[:] = ops.cast(sc.vi[:], bf16)
        for g in range(kv):
            # S = Q K^T, [key half][row][key], for every row; a row keeps its
            # own kv head's
            for ch in range(0, sn, 32):
                sc.acc[ch : ch + 32] = 0.0
            kg = k[g * dh * KEYS : (g + 1) * dh * KEYS]
            if sc.native:
                # in bf16 products, a dh lane at a time: [key quarter][row][key]
                ops.dot(
                    q.reshape(dh // 8, 1, rows, 8),
                    kg.reshape(dh // 8, 4, 4, 8).transpose(1, 0, 3, 2),
                    acc=sc.acc.reshape(4, 1, rows, 4),
                    inline=True,
                )
                for h in range(2):
                    at = h * rows * 8
                    sc.acc2[at : at + rows * 8].reshape(rows, 2, 4)[...] = (
                        sc.acc[at : at + rows * 8]
                        .reshape(2, rows, 4)
                        .transpose(1, 0, 2)
                    )
                acc = sc.acc2
            else:
                ops.dot(
                    q.reshape(dh // 8, 1, rows, 8),
                    kg.reshape(dh // 8, 2, 8, 8).transpose(1, 0, 3, 2),
                    acc=sc.acc.reshape(2, 1, rows, 8),
                    inline=True,
                )
                acc = sc.acc
            for ch in range(0, sn, 32):
                if sc.split:
                    sc.sv[ch : ch + 32] = ops.cast(acc[ch : ch + 32], bf16)
                    sc.lo[ch : ch + 32] = ops.cast(
                        acc[ch : ch + 32] - ops.cast(sc.sv[ch : ch + 32], f32), bf16
                    )
                    continue
                scaled = _scaled(ops.cast(acc[ch : ch + 32], bf16), sc)
                if g == 0:
                    sc.sv[ch : ch + 32] = scaled
                else:
                    sc.sv[ch : ch + 32] = ops.select(
                        ops.equal(sc.head[ch : ch + 32], float(g)),
                        scaled,
                        sc.sv[ch : ch + 32],
                    )

        if sc.split:
            sc.vm[:] = _row_max(sc, lambda ch: sc.sv[ch : ch + 32], sc.rmax)
            sc.vmb[:] = _rows8(sc.vm, sc)
            # the block's max as the pair (vm, dm): the top key's offset from
            # vm is its lo
            sc.dm[:] = _row_max(
                sc,
                lambda ch: _add(
                    _sub(sc.sv[ch : ch + 32], sc.vmb[ch % half : ch % half + 32]),
                    sc.lo[ch : ch + 32],
                ),
                sc.rmax2,
            )
            # the block raises the running max if (vm - m_hi) + (dm - m_lo) > 0
            rise = _add(_sub(sc.vm[:], m[0:16]), _sub(sc.dm[:], m[16:32]))
            sc.nh[:] = ops.select(rise > 0.0, sc.vm[:], m[0:16])
            sc.nl[:] = ops.select(rise > 0.0, sc.dm[:], m[16:32])
            # where it stays, the correction is exp(0), exactly 1
            sc.ec[:] = ops.maximum(
                _scaled(_add(_sub(m[0:16], sc.nh[:]), _sub(m[16:32], sc.nl[:])), sc),
                -87.0,
            )
            m[0:16] = sc.nh[:]
            m[16:32] = sc.nl[:]
            sc.vmb[:] = _rows8(sc.nh, sc)
            sc.lmb[:] = _rows8(sc.nl, sc)
            for ch in range(0, sn, 32):
                at = ch % half
                sc.e[ch : ch + 32] = ops.maximum(
                    _scaled(
                        _add(
                            _sub(sc.sv[ch : ch + 32], sc.vmb[at : at + 32]),
                            _sub(sc.lo[ch : ch + 32], sc.lmb[at : at + 32]),
                        ),
                        sc,
                    ),
                    -87.0,
                )
        else:
            sc.vm[:] = ops.maximum(
                _row_max(sc, lambda ch: sc.sv[ch : ch + 32], sc.rmax), m[0:16]
            )
            # exp(old max - new max); the new max is at least the old, so the
            # upper clamp never binds
            sc.ec[:] = ops.maximum(_sub(m[0:16], sc.vm[:]), -87.0)
            m[0:16] = sc.vm[:]
            sc.vmb[:] = _rows8(sc.vm, sc)
            for ch in range(0, sn, 32):
                # a valid key's score is at most the max, and an invalid
                # one's exp is not kept: the upper clamp never binds
                sc.e[ch : ch + 32] = ops.maximum(
                    _sub(sc.sv[ch : ch + 32], sc.vmb[ch % half : ch % half + 32]), -87.0
                )
        exp_hw(sc.e, sc.e, sc, sn)
        for ch in range(0, sn, 32):
            sc.simg[ch : ch + 32] = _in_reach(sc, ch, sc.e[ch : ch + 32], 0.0)
        exp_hw(sc.ec, sc.ec, sc, 16)
        sc.simg[sn : sn + 16] = sc.ec[:]
        if sc.parts:
            # the running max rides behind: the merge needs each part's
            sc.simg[sn + 16 : sn + 32] = m[0:16]
        # s in one copy: its reader takes it in one too, so the two sides of a
        # shared buffer hand it over the same number of times
        s[0 : sc.ssz] = sc.simg[0 : sc.ssz]


def kv_blk(s, v, y, l, blk, rtp, sc, m_last=None):
    """l = l c + the rows' score sums and y = c y + S V for block blk. The
    rescale is rounded first; the product is then added to it, or with
    seeded accumulated onto it. A block whose corrections are all exactly 1
    skips the rescale. A block past the context is skipped."""
    dh, kv, rows, sn = sc.dh, sc.kv, sc.rows, sc.sn
    tile = rows * 8

    def first():
        ops.fill(y, 0.0)
        ops.fill(l, 0.0)

    with _block(sc, blk, rtp, None if sc.parts else first):
        # s in one copy, as its writer made it
        sc.sl[0 : sc.ssz] = s[0 : sc.ssz]
        s = sc.sl
        if m_last is not None:
            # the running max of the last block that counted
            m_last[:] = s[sn + 16 : sn + 32]
        # the sums as a block product with ones: every lane of a row of
        # S x ones is the row's sum
        if not sc.reduce_l:
            ops.fill(sc.sums, 0.0)
            ops.dot(
                s[0:sn].reshape(2, 1, rows, 8),
                sc.ones.reshape(1, 2, 8, 8),
                acc=sc.sums.reshape(1, 1, rows, 8),
                inline=True,
            )
        sc.c2[:] = ops.cast(s[sn : sn + 16], f32)
        sc.corrb[:] = s[sn : sn + rows].reshape(rows, 1).broadcast_to(rows, 8)
        # l is [rows][8], every lane of a row its value
        if sc.reduce_l:
            # each row's sum over its keys as the kernel's reduce_add of 16:
            # keys k and k + 8 first, then halving
            half = sn // 2
            for ch in range(0, half, 32):
                sc.rs[ch : ch + 32] = ops.cast(s[ch : ch + 32], f32) + ops.cast(
                    s[half + ch : half + ch + 32], f32
                )
            for r in sc.real:
                at, kp = r // 2 * 16, r % 2 * 16
                sc.rm[:] = ops.bitcast(
                    ops.bitcast(sc.rs[at : at + 16], i32) & sc.keep[kp : kp + 16], f32
                )
                sc.sums[r * 8 : r * 8 + 1] = ops.reduce_add(sc.rm[:])
        if sc.reduce_l or sc.scalar_l:
            for r in sc.real:
                at = r * 8
                l[at : at + 1] = (
                    l[at : at + 1] * sc.c2[r : r + 1] + sc.sums[at : at + 1]
                )
        else:
            for ch in range(0, tile, 32):
                l[ch : ch + 32] = (
                    l[ch : ch + 32] * ops.cast(sc.corrb[ch : ch + 32], f32)
                    + sc.sums[ch : ch + 32]
                )
        sc.off[:] = ops.select(
            ops.not_equal(ops.bitcast(sc.c2[:], i32), 0x3F800000), 1, 0
        )
        sc.moved[0:1] = ops.reduce_max(sc.off[:])
        with ops.branch(sc.moved[0] > 0):
            for d in air.sequential(0, dh // 8):
                for ch in range(0, tile, 32):
                    y[d * tile + ch : d * tile + ch + 32] = (
                        ops.cast(sc.corrb[ch : ch + 32], f32)
                        * y[d * tile + ch : d * tile + ch + 32]
                    )
        vg = v.reshape(2, kv, dh // 8 * 64)
        # [K half][1][row][key]
        a = s[0:sn].reshape(2, 1, rows, 8)
        hg8 = sc.hg * 8

        def product(d):
            at = d * 64
            if sc.seeded:
                # SEEDED_TILES dh tiles at once: [tile][K half][8 keys][8]
                n = SEEDED_TILES
                ops.dot(
                    a,
                    vg[:, 0, at : at + 64 * n]
                    .reshape(2, n, 8, 8)
                    .transpose(1, 0, 2, 3),
                    acc=y[d * tile : (d + n) * tile].reshape(n, 1, rows, 8),
                    inline=True,
                )
                return
            # every kv head's block at once: [kv head][K half][8 keys][8]
            for ch in range(0, tile * kv, 32):
                sc.t[ch : ch + 32] = 0.0
            ops.dot(
                a,
                vg[:, :, at : at + 64].reshape(2, kv, 8, 8).transpose(1, 0, 2, 3),
                acc=sc.t.reshape(kv, 1, rows, 8),
                inline=True,
            )
            for g in range(kv):
                yo, to = d * tile + g * hg8, g * tile + g * hg8
                y[yo : yo + hg8] = sc.t[to : to + hg8] + y[yo : yo + hg8]

        if sc.seeded:
            for d in air.sequential(0, dh // 8 // SEEDED_TILES):
                product(d * SEEDED_TILES)
        else:
            for d in range(dh // 8):
                product(d)


def kv_fin(y, l, o, sc):
    """o = bf16(bf16(y) * bf16(inv(l))) per row, one reciprocal per row from
    the core's inverse unit, as [DH / 8][sc.o_rows][8]: every row, or with
    more than one kv head and padding, the real heads packed."""
    rows, tile = sc.rows, sc.rows * 8
    for row in sc.real:
        sc.inv[row : row + 1] = ops.cast(1.0 / l[row * 8 : row * 8 + 1], bf16)
    sc.invb[:] = sc.inv[0:rows].reshape(rows, 1).broadcast_to(rows, 8)
    padded = sc.o_rows < rows
    out = sc.op if padded else o
    for d in air.sequential(0, sc.dh // 8):
        for ch in range(0, tile, 32):
            at = d * tile + ch
            out[at : at + 32] = ops.cast(
                ops.cast(ops.cast(y[at : at + 32], bf16), f32)
                * ops.cast(sc.invb[ch : ch + 32], f32),
                bf16,
            )
    if padded:
        packed = len(sc.real) * 8
        for d in air.sequential(0, sc.dh // 8):
            for i, r in enumerate(sc.real):
                to, at = d * packed + i * 8, d * tile + r * 8
                o[to : to + 8] = sc.op[at : at + 8]


def conv_o(mix, o, cu, arm, sc):
    """On a ShortConv wave (arm 1), o is CU cu's slice of the mixer's output
    instead, permuted to o's [DH / 8][head][8] from its natural [head][DH]."""
    qh, dh = len(sc.real), sc.dh
    with ops.switch(arm > 0):
        with ops.switch(arm < 2):
            src = mix[cu * qh * dh : (cu + 1) * qh * dh]
            o[0 : qh * dh].reshape(dh // 8, qh, 8)[...] = src.reshape(
                qh, dh // 8, 8
            ).transpose(1, 0, 2)


def kv_reset(y, l, m_last, sc):
    """A part's state before its first block."""
    ops.fill(y, 0.0)
    ops.fill(l, 0.0)
    m_last[:] = LOWEST


def kv_fin_part(y, l, m_last, o, sc):
    """A part's result for the merge: y / l per row, zero where the part saw
    no key, then l and the running max as f32 behind it, in at least 32
    lanes. A row's inverse is of l + 2^-100, which only keeps an empty part's
    finite."""
    rows, tile, n = sc.rows, sc.rows * 8, sc.dh * sc.rows
    for r in range(rows):
        at = r * 8
        sc.inv[r : r + 1] = ops.cast(1.0 / (l[at : at + 1] + 2.0**-100), bf16)
        sc.tail[r : r + 1] = l[at : at + 1]
        sc.tail[rows + r : rows + r + 1] = ops.cast(m_last[r : r + 1], f32)
    # whole 32-lane runs: o has room for them
    w = max(4 * rows, 32)
    o[n : n + w] = ops.bitcast(ops.bitcast(sc.tail[0 : w // 2], i16), bf16)
    sc.invb[:] = sc.inv[0:rows].reshape(rows, 1).broadcast_to(rows, 8)
    for d in air.sequential(0, sc.dh // 8):
        for ch in range(0, tile, 32):
            at = d * tile + ch
            o[at : at + 32] = ops.cast(
                ops.cast(ops.cast(y[at : at + 32], bf16), f32)
                * ops.cast(sc.invb[ch : ch + 32], f32),
                bf16,
            )


def merge(p0, p1, o, sc):
    """The two parts' results into one: each row weighted by its share of
    the combined softmax denominator."""
    rows, tile, n = sc.rows, sc.rows * 8, sc.dh * sc.rows
    # each part's tail, f32 from its two bf16 halves
    for t, pp in ((sc.t0, p0), (sc.t1, p1)):
        for j in range(2 * rows):
            at = n + 2 * j

            def half(i):
                return ops.cast(ops.bitcast(pp[at + i : at + i + 1], i16), i32)

            sc.bits[j : j + 1] = (half(0) & 0xFFFF) | (half(1) << 16)
        t[0 : 2 * rows] = ops.bitcast(sc.bits[0 : 2 * rows], f32)
    ops.fill(sc.m0, 0.0)
    ops.fill(sc.m1, 0.0)
    for r in range(rows):
        sc.m0[r : r + 1] = ops.cast(sc.t0[rows + r : rows + r + 1], bf16)
        sc.m1[r : r + 1] = ops.cast(sc.t1[rows + r : rows + r + 1], bf16)
    # exp(m - max) per part; the upper clamp never binds
    sc.ec[:] = ops.maximum(_sub(sc.m0[:], ops.maximum(sc.m0[:], sc.m1[:])), -87.0)
    exp_hw(sc.e0, sc.ec, sc, 16)
    sc.ec[:] = ops.maximum(_sub(sc.m1[:], ops.maximum(sc.m0[:], sc.m1[:])), -87.0)
    exp_hw(sc.e1, sc.ec, sc, 16)
    for r in range(rows):
        a0 = ops.cast(sc.e0[r : r + 1], f32) * sc.t0[r : r + 1]
        a1 = ops.cast(sc.e1[r : r + 1], f32) * sc.t1[r : r + 1]
        sc.a[r : r + 1] = a0
        sc.a[16 + r : 17 + r] = a1
        sc.a[32 + r : 33 + r] = 1.0 / (sc.a[r : r + 1] + sc.a[16 + r : 17 + r])
        sc.w0[r : r + 1] = ops.cast(sc.a[r : r + 1] * sc.a[32 + r : 33 + r], bf16)
        sc.w1[r : r + 1] = ops.cast(sc.a[16 + r : 17 + r] * sc.a[32 + r : 33 + r], bf16)
    sc.w0b[:] = sc.w0[0:rows].reshape(rows, 1).broadcast_to(rows, 8)
    sc.w1b[:] = sc.w1[0:rows].reshape(rows, 1).broadcast_to(rows, 8)
    for d in air.sequential(0, sc.dh // 8):
        for ch in range(0, tile, 32):
            at = d * tile + ch
            o[at : at + 32] = ops.cast(
                ops.fma(
                    ops.cast(p1[at : at + 32], f32),
                    ops.cast(sc.w1b[ch : ch + 32], f32),
                    ops.cast(p0[at : at + 32], f32)
                    * ops.cast(sc.w0b[ch : ch + 32], f32),
                ),
                bf16,
            )
