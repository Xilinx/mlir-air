# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The B8/B16 attention shard's arithmetic on air.api: four queries of eight
heads (two KV heads of four), DH 128, one 16-key block at a time.

The queries are taken in pairs and the heads in their two KV groups; a pair's
rows of one group are its two queries' four heads, eight rows. Layouts:
  q    [DH / 8][group][4 queries][4 heads][8]
  k    [group][DH / 8][16 keys][8]             (as streamed)
  v    [key half][group][DH / 8][8 keys][8]    (as streamed)
  s    [pair][group][16 keys][8 rows]          scores, transposed
  m    [pair][group][8 rows] twice             running max
  c    [pair][group][8 rows] f32               this block's correction
  den  [pair][group][8 rows] twice, f32 bits   softmax denominator, kept as
                                               i32 so that a query's rows can
                                               be picked by an integer compare
  y    [pair][group][DH / 8][4 heads][8] f32   output sum of a pair's first
                                               query; y2 of its second
Every block product is an 8x8 bfp16 one."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16, i32

PAIRS = 2
GROUPS = 2
ROWS = 8
KEYS = 16
DH = 128
WIDTH = 8 * DH
# bf16(1 / sqrt(DH))
SCALE = 0.08837890625
I16_MIN, I16_MAX = -32768, 32767
# the largest finite bf16, negated: a masked score
LOWEST = -3.3895313892515355e38
# exp_bf16's bf16 constants: log2(e) as two parts, +-1.5 * 2^23, one, and
# the cubic for 2^-r
EXP_CONSTANTS = (
    1.4453125,
    -0.00262451171875,
    12582912.0,
    -12582912.0,
    1.0,
    -0.69140625,
    0.2421875,
    -0.054931640625,
)


def pv_seed_kernel():
    """_pv_full's block product for a group whose corrections are all 1, the
    generated function of pv_gen.py: pv_seed_asm(s, v, y, y2, group). One
    declaration per module, shared by its shards' Scratch."""
    return air.extern("pv_seed_asm", link_with="pv_seed.o", scalars=[i32])


class Scratch:
    """A shard core's temporaries and constants. causal shifts a pair's
    second query one key further; pv_seed is pv_seed_kernel()'s kernel."""

    def __init__(self, scope, causal, pv_seed):
        def buf(n, dtype, width):
            return air.alloc([n], dtype, scope=scope, vector=width)

        self.ones = buf(128, bf16, 32)
        ops.fill(self.ones, 1.0)
        self.k = buf(len(EXP_CONSTANTS) * 32, bf16, 32)
        for i, v in enumerate(EXP_CONSTANTS):
            self.k[i * 32 : i * 32 + 32] = v
        # 1..16, and per row 0, or -1 for a pair's second query when causal
        self.keys = buf(16, bf16, 16)
        self.keys[0:1] = 1.0
        for n in (1, 2, 4, 8):
            self.keys[n : 2 * n] = self.keys[0:n] + float(n)
        self.shift = buf(16, bf16, 16)
        ops.fill(self.shift, 0.0)
        for row in (4, 12):
            self.shift[row : row + 4] = float(-causal)
        # per score lane [key][row]: the key + 1 that the first query's count
        # of valid keys is compared with
        self.pos = buf(128, bf16, 32)
        self.pos.reshape(KEYS, ROWS)[...] = ops.cast(
            ops.cast(self.keys.reshape(KEYS, 1).broadcast_to(KEYS, ROWS), f32)
            + ops.cast(self.shift[0:8].reshape(1, ROWS).broadcast_to(KEYS, ROWS), f32),
            bf16,
        )
        # per V lane of a key half's block [key][8]: the key + 1
        self.kpos = buf(128, bf16, 32)
        self.kpos.reshape(KEYS, 8)[...] = self.keys.reshape(KEYS, 1).broadcast_to(
            KEYS, 8
        )
        self.vi = buf(32, i16, 32)
        self.valid = buf(32, bf16, 32)
        self.acc = buf(128, f32, 32)
        self.sums = buf(64, f32, 32)
        self.t = buf(64, f32, 32)
        self.c2 = buf(16, f32, 16)
        # per group: whether a correction of its four queries is not 1
        self.off = buf(16, i32, 16)
        self.moved = buf(16, i32, 16)
        self.t2 = buf(128, f32, 32)
        self.corrb = buf(128, bf16, 32)
        # per row, twice: which query of the pair it belongs to
        self.rowq = buf(16, i32, 16)
        ops.fill(self.rowq, 0)
        for row in (4, 12):
            self.rowq[row : row + 4] = 1
        self.f32 = buf(32, bf16, 32)
        # both groups' new max and corrections, sixteen lanes each
        self.vm = buf(32, bf16, 16)
        self.vmb = buf(32, bf16, 32)
        self.ec = buf(32, bf16, 16)
        self.ee = buf(32, bf16, 32)
        self.e = buf(128, bf16, 32)
        self.te = buf(128, bf16, 32)
        self.bias = buf(128, f32, 32)
        self.inv = buf(16, bf16, 16)
        self.invb = buf(32, bf16, 32)
        self.pv_seed = pv_seed


def exp_bf16(dst, x, sc, n=32):
    """dst = exp(x) in bf16 over n lanes, x in [-87, 88]: with
    y = x log2(e) and n = round(y), 2^(y - n) is a cubic in
    bf16 multiply-accumulates and n is added to the result's exponent bits.
    Each step is taken for every 32 lanes before the next, so the pieces are
    independent."""

    def kc(i):
        return ops.cast(sc.k[i * 32 : i * 32 + 32], f32)

    hi, lo, rb, nrb, one, c1, c2, c3 = (kc(i) for i in range(8))
    chunks = range(0, n, 32)

    def xf(c):
        return ops.cast(x[c : c + 32], f32)

    def biased(c):
        # x log2(e) + 1.5 * 2^23: the low bits of the sum are round(y)
        return ops.fma(one, rb, ops.fma(xf(c), lo, xf(c) * hi))

    for c in chunks:
        sc.bias[c : c + 32] = biased(c)
    # n - y, exact in f32, continuing the same sum; then 2^-r on [-0.5, 0.5]
    for c in chunks:
        minus_r = ops.fma(-xf(c), hi, ops.fma(one, nrb, biased(c)))
        sc.te[c : c + 32] = ops.cast(ops.fma(-xf(c), lo, minus_r), bf16)
    # n, the low half of the sum's bits, added to the exponent of p's bits;
    # each clamp is the srs's saturation, and never binds
    for c in chunks:
        r = ops.cast(sc.te[c : c + 32], f32)
        r2 = ops.cast(ops.cast(r * r, bf16), f32)
        r3 = ops.cast(ops.cast(r2 * r, bf16), f32)
        p = ops.cast(ops.fma(r3, c3, ops.fma(r2, c2, ops.fma(one, one, r * c1))), bf16)
        n_ = ops.cast(
            ops.minimum(
                ops.maximum(
                    ops.bitcast(sc.bias[c : c + 32], i32) - 0x4B400000, I16_MIN
                ),
                I16_MAX,
            ),
            i16,
        )
        shifted = ops.minimum(ops.maximum(ops.cast(n_, i32) << 7, I16_MIN), I16_MAX)
        dst[c : c + 32] = ops.bitcast(
            ops.bitcast(p, i16) + ops.cast(shifted, i16), bf16
        )


def qk_tile(q, k, m, c, s, block, length, causal, sc):
    """Scores of the four queries against one 16-key block, then the online
    softmax step: s = exp(score - running max), the running max m and the
    correction c = exp(old max - new max), per row. A pair is skipped where
    its second query has no valid key; a first query with none keeps its
    max."""
    with ops.switch(block < 1):
        m[:] = LOWEST
    for pair in air.sequential(0, PAIRS):
        valid = length + pair * 2 * causal - block * 16
        with ops.switch(valid + causal > 0):
            sc.vi[:] = valid
            sc.valid[:] = ops.cast(sc.vi[:], bf16)
            for group in range(GROUPS):
                pg = pair * GROUPS + group
                so, mo = pg * KEYS * ROWS, pg * 16
                # S^T = K Q^T, [key half][key][row]
                for ch in range(0, 128, 32):
                    sc.acc[ch : ch + 32] = 0.0
                ops.dot(
                    k[group * DH * KEYS : (group + 1) * DH * KEYS].reshape(
                        DH // 8, 2, 8, 8
                    ),
                    q.reshape(DH // 8, GROUPS * PAIRS, 8, 8)[
                        :, group * PAIRS + pair : group * PAIRS + pair + 1, :, :
                    ].transpose(1, 0, 3, 2),
                    acc=sc.acc.reshape(1, 2, 8, 8),
                    inline=True,
                )

                def scaled(ch):
                    return ops.cast(
                        ops.cast(ops.cast(sc.acc[ch : ch + 32], bf16), f32) * SCALE,
                        bf16,
                    )

                for ch in range(0, 128, 32):
                    s[so + ch : so + ch + 32] = scaled(ch)
                # each row's max over its valid keys

                def masked(ch):
                    return ops.select(
                        sc.pos[ch : ch + 32] <= sc.valid[:], scaled(ch), LOWEST
                    )

                sc.f32[:] = ops.maximum(
                    ops.maximum(masked(0), masked(32)),
                    ops.maximum(masked(64), masked(96)),
                )
                gm = group * 16

                def rows(at):
                    return sc.f32[at : at + 8].reshape(1, 8).broadcast_to(2, 8)

                # the new max: each row's keys lie in lanes equal mod 8
                vm = ops.maximum(
                    ops.maximum(
                        ops.maximum(rows(0), rows(8)), ops.maximum(rows(16), rows(24))
                    ),
                    m[mo : mo + 16],
                )
                sc.vm[gm : gm + 16] = vm
                # exp(old max - new max), clamped
                corr = ops.cast(
                    ops.cast(m[mo : mo + 16], f32) - ops.cast(vm, f32), bf16
                )
                # (the new max is at least the old: the upper clamp never binds)
                sc.ec[gm : gm + 16] = ops.maximum(corr, -87.0)
            # both groups' corrections in one exp
            exp_bf16(sc.ee, sc.ec, sc)
            for group in air.sequential(0, GROUPS):
                pg = pair * GROUPS + group
                so, mo, co, gm = pg * KEYS * ROWS, pg * 16, pg * ROWS, group * 16
                c[co : co + 8] = ops.cast(sc.ee[gm : gm + 8], f32)
                m[mo : mo + 16] = ops.select(
                    sc.shift[:] < sc.valid[0:16], sc.vm[gm : gm + 16], m[mo : mo + 16]
                )
                sc.vmb[:] = sc.vm[gm : gm + 8].reshape(1, 8).broadcast_to(4, 8)
                for ch in range(0, 128, 32):
                    d = ops.cast(
                        ops.cast(s[so + ch : so + ch + 32], f32)
                        - ops.cast(sc.vmb[:], f32),
                        bf16,
                    )
                    # a valid key's score is at most the max, and an invalid
                    # one's exp is not kept: the upper clamp never binds
                    sc.e[ch : ch + 32] = ops.maximum(d, -87.0)
                exp_bf16(sc.e, sc.e, sc, 128)
                for ch in range(0, 128, 32):
                    s[so + ch : so + ch + 32] = ops.select(
                        sc.pos[ch : ch + 32] <= sc.valid[:], sc.e[ch : ch + 32], 0.0
                    )


def _queries(query):
    """(query of the pair, context that runs it) for both queries, or for a
    run-time one alone."""
    import contextlib

    if query is None:
        return [(0, contextlib.nullcontext()), (1, contextlib.nullcontext())]
    return [(0, ops.switch(query < 1)), (1, ops.switch(query > 0))]


def _pv_den(s, den, c, pair, group, sc, query=None):
    """den = den * c + the scores' sums for one row group of a pair: both its
    queries, or with query (a run-time 0 or 1) that one alone."""
    pg = pair * GROUPS + group
    so, do, co = pg * KEYS * ROWS, pg * 16, pg * ROWS
    # the sums as a block product with ones: every row of ones x S^T is the
    # eight rows' sums
    ops.fill(sc.sums, 0.0)
    ops.dot(
        sc.ones.reshape(2, 1, 8, 8),
        s[so : so + 128].reshape(1, 2, 8, 8),
        acc=sc.sums.reshape(1, 1, 8, 8),
        inline=True,
    )
    sc.c2[:] = c[co : co + 8].reshape(1, 8).broadcast_to(2, 8)
    update = ops.bitcast(
        ops.bitcast(den[do : do + 16], f32) * sc.c2[:] + sc.sums[0:16], i32
    )
    if query is None:
        den[do : do + 16] = update
    else:
        # the rows of the one query
        den[do : do + 16] = ops.select(
            (sc.rowq[:] ^ query) < 1, update, den[do : do + 16]
        )


def _pv_rows(s, v, y, y2, den, c, pair, group, sc, query=None):
    """den = den * c + the scores' sums and y = c * y + S V for one row group
    of a pair: both its queries, or with query (a run-time 0 or 1) that one
    alone."""
    _pv_den(s, den, c, pair, group, sc, query)
    pg = pair * GROUPS + group
    so, co = pg * KEYS * ROWS, pg * ROWS
    st = s[so : so + 128]
    sc.corrb[0:64] = ops.cast(c[co : co + 8].reshape(8, 1).broadcast_to(8, 8), bf16)
    base = pg * (DH // 8 * 32)
    vg = v.reshape(2, GROUPS * DH // 8 * 64)

    def rows(queries):
        for d in air.sequential(0, DH // 8):
            blk = (group * (DH // 8) + d) * 64
            sc.t[0:32] = 0.0
            sc.t[32:64] = 0.0
            ops.dot(
                st.reshape(2, 1, 8, 8).transpose(0, 1, 3, 2),
                vg[:, blk : blk + 64].reshape(1, 2, 8, 8),
                acc=sc.t.reshape(1, 1, 8, 8),
                inline=True,
            )
            at = base + d * 32
            for i in queries:
                yq = (y, y2)[i]
                yq[at : at + 32] = (
                    sc.t[i * 32 : i * 32 + 32]
                    + ops.cast(sc.corrb[i * 32 : i * 32 + 32], f32) * yq[at : at + 32]
                )

    if query is None:
        rows((0, 1))
    else:
        for i, live in _queries(query):
            with live:
                rows((i,))


def _pv_full(s, v, y, y2, den, c, sc, reuse):
    """_pv_rows for a block every query sees whole, both pairs at once so they
    share each V block. With reuse, a group whose sixteen corrections are all
    exactly 1 adds S V to y without rescaling it."""
    vg = v.reshape(2, GROUPS * DH // 8 * 64)
    sg = s[0 : PAIRS * GROUPS * KEYS * ROWS].reshape(PAIRS, GROUPS * KEYS * ROWS)
    if reuse:
        for group in range(GROUPS):
            sc.off.reshape(PAIRS, 8)[:, :] = ops.select(
                ops.not_equal(
                    ops.bitcast(c.reshape(PAIRS, GROUPS, 8)[:, group, :], i32),
                    0x3F800000,
                ),
                1,
                0,
            )
            sc.moved[group : group + 1] = ops.reduce_max(sc.off[:])
    for group in air.sequential(0, GROUPS):
        for pair in air.sequential(0, PAIRS):
            _pv_den(s, den, c, pair, group, sc)
        so = group * KEYS * ROWS
        # [K half][pair][row][key]
        a = sg[:, so : so + 128].reshape(PAIRS, 2, 8, 8).transpose(1, 0, 3, 2)

        def at(pair, d):
            return (pair * GROUPS + group) * (DH // 8 * 32) + d * 32

        def product(d):
            blk = (group * (DH // 8) + d) * 64
            for pair in range(PAIRS):
                for i in range(2):
                    sc.t2[pair * 64 + i * 32 : pair * 64 + i * 32 + 32] = 0.0
            ops.dot(
                a,
                vg[:, blk : blk + 64].reshape(1, 2, 8, 8),
                acc=sc.t2.reshape(1, PAIRS, 8, 8),
                inline=True,
            )

        def rescaled():
            for pair in range(PAIRS):
                co = (pair * GROUPS + group) * ROWS
                sc.corrb[pair * 64 : pair * 64 + 64] = ops.cast(
                    c[co : co + 8].reshape(8, 1).broadcast_to(8, 8), bf16
                )
            # c * y first, rounded as the kernel's own product is; then the
            # block product is added to it
            for d in air.sequential(0, DH // 8):
                for pair in range(PAIRS):
                    for i in range(2):
                        q = slice(pair * 64 + i * 32, pair * 64 + i * 32 + 32)
                        yq = (y, y2)[i][at(pair, d) : at(pair, d) + 32]
                        yq[:] = ops.cast(sc.corrb[q], f32) * yq[:]
            for d in air.sequential(0, DH // 8):
                product(d)
                for pair in range(PAIRS):
                    for i in range(2):
                        q = slice(pair * 64 + i * 32, pair * 64 + i * 32 + 32)
                        yq = (y, y2)[i][at(pair, d) : at(pair, d) + 32]
                        yq[:] = sc.t2[q] + yq[:]

        if reuse:
            with ops.branch(sc.moved[group] < 1) as unit:
                # y, y2 += S V as one block product onto the stored sums
                sc.pv_seed(s, v, y, y2, group)
            with unit.otherwise():
                rescaled()
        else:
            rescaled()


def pv_tile(s, v, y, y2, den, c, block, length, causal, sc, reuse=False):
    """den = den * c + the scores' sums and y = c * y + S V for the four
    queries, the product and the rescale rounded separately, then added.

    The queries go from the last; one that does not see
    the whole block first clears, in place, the values of the keys it does not
    see -- bfp16 shares exponents across keys, so a value it ignores would
    still change its operands -- and as each query sees no more keys than the
    next, every one sees exactly its own. A pair whose queries both see the
    whole block is taken whole; a query with no valid key is left as it is."""
    with ops.switch(block < 1):
        ops.fill(y, 0.0)
        ops.fill(y2, 0.0)
        ops.fill(den, 0)
    with ops.branch(length - block * 16 >= 16) as full:
        _pv_full(s, v, y, y2, den, c, sc, reuse)
    # otherwise pairs from the last; a pair whose first query sees the whole
    # block is taken whole
    with full.otherwise():
        for pair_back in air.sequential(0, PAIRS):
            pair = PAIRS - 1 - pair_back
            first_valid = length + pair * 2 * causal - block * 16
            if True:
                for query_back in air.sequential(0, 2):
                    query = 1 - query_back
                    valid = first_valid + query * causal
                    with ops.switch(valid > 0):
                        with ops.switch(valid < 16):
                            sc.vi[:] = valid
                            sc.valid[:] = ops.cast(sc.vi[:], bf16)
                            blocks = GROUPS * DH // 8
                            for half in range(2):
                                # a half all of whose keys are valid keeps its values
                                with ops.switch(valid < 8 * half + 8):
                                    for b in air.sequential(0, blocks):
                                        for ch in range(0, 64, 32):
                                            at = (half * blocks + b) * 64 + ch
                                            kp = half * 64 + ch
                                            v[at : at + 32] = ops.select(
                                                sc.kpos[kp : kp + 32] <= sc.valid[:],
                                                v[at : at + 32],
                                                0.0,
                                            )
                        for group in air.sequential(0, GROUPS):
                            _pv_rows(s, v, y, y2, den, c, pair, group, sc, query)


def fin_tile(y, y2, den, o, first, sc):
    """o[first + query] = bf16(bf16(y) * bf16(inv(den))) per head, one
    reciprocal per head from the core's inverse unit; o is
    [query][DH / 8][8 heads][8]."""
    for pair in air.sequential(0, PAIRS):
        for group in air.sequential(0, GROUPS):
            pg = pair * GROUPS + group
            for row in air.sequential(0, ROWS):
                at = pg * 16 + row
                sc.inv[row : row + 1] = ops.cast(
                    1.0 / ops.bitcast(den[at : at + 1], f32), bf16
                )
            for i, yq in enumerate((y, y2)):
                sc.invb.reshape(4, 8)[...] = (
                    sc.inv[i * 4 : i * 4 + 4].reshape(4, 1).broadcast_to(4, 8)
                )
                row0 = (first + pair * 2 + i) * WIDTH + group * 32
                base = pg * (DH // 8 * 32)
                for d in air.sequential(0, DH // 8):
                    o[row0 + d * 64 : row0 + d * 64 + 32] = ops.cast(
                        ops.cast(
                            ops.cast(yq[base + d * 32 : base + d * 32 + 32], bf16), f32
                        )
                        * ops.cast(sc.invb[:], f32),
                        bf16,
                    )


def _copy(dst, to, src, at, n):
    """dst[to : to + n] = src[at : at + n], 64 elements at a time."""
    for i in air.sequential(0, n // 64):
        for h in range(0, 64, 32):
            dst[to + i * 64 + h : to + i * 64 + h + 32] = src[
                at + i * 64 + h : at + i * 64 + h + 32
            ]


def relay_query(out, q):
    """A relay frame's four queries of a KV group's 16 heads, [query][DH / 8]
    [head][8], as its two shards' q: shard cu's eight heads, at cu * 4096."""
    for d in air.sequential(0, DH // 8):
        for cu in range(2):
            for group in range(GROUPS):
                for query in range(4):
                    to = cu * 4096 + (d * GROUPS + group) * 128 + query * 32
                    at = query * 2048 + d * 128 + cu * 64 + group * 32
                    out[to : to + 32] = q[at : at + 32]


def relay_key(out, k):
    _copy(out, 0, k, 0, 8192)


def copy_query(o, k):
    """A shard's q, the first half of its output buffer o, from its relayed
    frame."""
    _copy(o, 0, k, 0, 4096)


def join_send(stage, o, part):
    """Part `part` of the second core's four output rows into the cascade
    frame: 512 words, then zeros."""
    _copy(stage, 0, o, 4096 + part * 512, 512)
    for h in range(512, 768, 32):
        stage[h : h + 32] = 0.0


def join_receive(o, stage, part):
    _copy(o, 4096 + part * 512, stage, 0, 512)
