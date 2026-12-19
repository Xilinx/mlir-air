# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Gemma4 attention for an eight-token block on one shard, on air.api: two
tokens and the four query heads of one KV head, so the eight rows of a block
product are (token, head) pairs, row = token * 4 + head.

Q, K and V all arrive as [DH/8][row or key][8]: Q one frame of eight rows,
K and V eight keys at a time. Each row keeps an online softmax state (running
max, denominator) in f32 and its output sum as [DH/8][row][8] in f32.

A row of token t sees keys [visible + t - window, visible + t), `visible`
being the first token's count and window 0 meaning no lower bound. BFP16
shares one exponent between the eight keys of a V tile, so in a block that
some row sees only part of, each token's rows are computed with the keys it
does not see zeroed first. A block is cut by the window's start or by the
causal end, never both: the less restricted token goes first, so each zeroing
only removes keys the next token does not see either.

A sliding layer (window != 0) has its 256-wide heads spread into the
512-wide slots, q and k as [lo | 0 | hi | 0] and v as [v | 0], so its
products skip the zero quarters and halves.

The running max moves only when a score passes it by more than LAZY_MAX, so
the output's rescale is rare; probabilities then reach exp(LAZY_MAX) before
the final division.

Row maxima are taken on the f32 bits as i32, in an order that matches the
values', and the rows are padded to sixteen lanes, the width the reductions
take."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i16, i32

from common.attn_ops import EXP_CONSTANTS, exp_bf16

DH = 512
D8 = DH // 8
ROWS = KEYS = 8
LAZY_MAX = 8.0
# a masked score, and the least exponent exp_bf16 takes
NEG = -3.0e38
EXP_MIN = -87.0
NEG_BITS = -10374682  # NEG's f32 bits, 0xFF61B1E6, as an i32
I32_MIN = -(2**31)


class Scratch:
    """A shard core's temporaries and constants."""

    def __init__(self, scope):
        def buf(n, dtype, width=32):
            return air.alloc([n], dtype, scope=scope, vector=width)

        # exp_bf16's constants and temporaries, 64 lanes
        self.k = buf(len(EXP_CONSTANTS) * 32, bf16)
        for i, v in enumerate(EXP_CONSTANTS):
            self.k[i * 32 : i * 32 + 32] = v
        self.bias = buf(64, f32)
        self.te = buf(64, bf16)
        # 0..15 in i32 and i16
        self.iota = buf(16, i32, 16)
        self.iota16 = buf(32, i16)
        for n in (self.iota, self.iota16):
            n[0:1] = 0
            for w in (1, 2, 4, 8):
                n[w : 2 * w] = n[0:w] + w
        # per score lane [row][key], key - the row's token, in i32 and i16;
        # per V lane [key][8], the key, in i16
        self.d = buf(64, i32, 16)
        self.d16 = buf(64, i16)
        for t in range(2):
            self.d[t * 32 : t * 32 + 32].reshape(4, KEYS)[...] = (
                self.iota[0:KEYS].reshape(1, KEYS).broadcast_to(4, KEYS) - t
            )
            self.d16[t * 32 : t * 32 + 32].reshape(4, KEYS)[...] = (
                self.iota16[0:KEYS].reshape(1, KEYS).broadcast_to(4, KEYS) - t
            )
        self.key16 = buf(64, i16)
        self.key16.reshape(KEYS, 8)[...] = (
            self.iota16[0:KEYS].reshape(KEYS, 1).broadcast_to(KEYS, 8)
        )
        # the P rows each pass over V keeps: token 0's, token 1's, all
        self.rows = buf(3 * 64, bf16)
        ops.fill(self.rows, 0.0)
        self.rows[0:32] = 1.0
        self.rows[96:192] = 1.0
        # a layer's geometry, full and sliding: d tiles of P V, chunks of
        # sixteen q/k d tiles and where each starts
        self.full = buf(16, i32, 16)
        self.sliding = buf(16, i32, 16)
        for g, vals in (
            (self.full, (D8, 4, 0, 16, 32, 48)),
            (self.sliding, (D8 // 2, 2, 0, 32)),
        ):
            ops.fill(g, 0)
            for i, n in enumerate(vals):
                g[i : i + 1] = n
        self.geo = buf(16, i32, 16)
        self.two = buf(16, i32, 16)
        ops.fill(self.two, 2)
        self.order = buf(16, i32, 16)
        self.w = buf(16, i32, 16)
        self.hi = buf(16, i32, 16)
        self.lo = buf(16, i32, 16)
        self.kind = buf(16, i32, 16)
        self.w16 = buf(32, i16)
        self.hi16 = buf(32, i16)
        self.lo16 = buf(32, i16)
        self.keep = buf(64, i32, 16)
        self.off = buf(64, i32, 16)
        self.k16 = buf(64, i16)
        self.kd16 = buf(64, i16)
        self.keepb = buf(64, bf16)
        self.vkeep = buf(64, bf16)
        self.s = buf(64, f32)
        self.e = buf(64, bf16)
        self.xb = buf(64, bf16)
        # rows padded to sixteen lanes with the reductions' identities
        self.kp = buf(128, i32, 16)
        ops.fill(self.kp, I32_MIN)
        self.ep = buf(128, bf16)
        ops.fill(self.ep, 0.0)
        self.rk = buf(16, i32, 16)
        ops.fill(self.rk, I32_MIN)
        self.rs = buf(16, f32, 16)
        ops.fill(self.rs, 0.0)
        self.t = buf(16, f32, 16)
        self.mi = buf(16, i32, 16)
        self.mold = buf(16, f32, 16)
        self.flag = buf(16, i32, 16)
        self.corr = buf(32, bf16)
        self.cv = buf(64, bf16)
        self.inv = buf(16, bf16, 16)
        self.ib = buf(ROWS * 32, bf16)


def start(frame, q, y, m, l, sc):
    """Keep this shard's Q frame; reset the softmax state."""
    for i in air.sequential(0, D8 * 64, 32):
        q[i : i + 32] = frame[i : i + 32]
    ops.fill(y, 0.0)
    m[:] = NEG
    l[:] = 0.0


def block(q, k, v, y, m, l, blk, visible, window, sc):
    """One block of eight keys, keys [8 * blk, 8 * blk + 8)."""
    blk, visible, window = (coerce_index(n) for n in (blk, visible, window))
    base = blk * KEYS
    sc.w[:] = window
    sc.geo[:] = ops.select(ops.equal(sc.w[:], 0), sc.full[:], sc.sliding[:])
    npv, chunks = coerce_index(sc.geo[0]), coerce_index(sc.geo[1])
    # keys a row sees: key - token in [lo, hi)
    sc.hi[:] = visible - base
    sc.lo[:] = visible - window - base
    sc.lo[:] = ops.select(ops.equal(sc.w[:], 0), -KEYS, sc.lo[:])
    sc.w16[:] = window
    sc.hi16[:] = visible - base
    sc.lo16[:] = visible - window - base
    sc.lo16[:] = ops.select(ops.equal(sc.w16[:], 0), -KEYS, sc.lo16[:])
    # the block's case: 0 no row sees a key of it, 1 every row sees all of
    # them, 2 cut by the causal end, 3 cut by the window's start
    hi, lo = sc.hi[:], sc.lo[:]
    cut = ops.select(lo >= 0, 3, 2)
    sc.kind[:] = ops.select(
        hi >= 0,
        ops.select(
            lo < KEYS, ops.select(hi >= KEYS, ops.select(lo < 0, 1, cut), cut), 0
        ),
        0,
    )
    # the passes over V: one with every row for a whole block; a partial
    # block's two tokens, the less restricted first; lane 15 the count
    sc.order[:] = ops.select(
        ops.equal(sc.kind[:], 1),
        sc.two[:],
        sc.iota[:] ^ ops.select(ops.equal(sc.kind[:], 3), 0, 1),
    )
    sc.order[15:16] = ops.select(ops.equal(sc.kind[15:16], 1), 1, 2)
    kind = coerce_index(sc.kind[0])
    with ops.branch(kind != 0):
        # S = Q K^T, rows x keys, f32
        ops.fill(sc.s, 0.0)
        for c in air.sequential(0, chunks):
            at = coerce_index(sc.geo[2 + c])
            ops.dot(
                q.reshape(D8, 1, 8, 8)[at : at + 16, :, :, :],
                k.reshape(D8, 1, 8, 8)[at : at + 16, :, :, :].transpose(1, 0, 3, 2),
                acc=sc.s.reshape(1, 1, 8, 8),
                inline=True,
            )
        with ops.branch(kind != 1):
            # a key the row does not see scores NEG, and has probability 0
            sc.keep[:] = ops.select(
                sc.d[:] < sc.hi[0:1].broadcast_to(64),
                ops.select(sc.d[:] >= sc.lo[0:1].broadcast_to(64), 1, 0),
                0,
            )
            sc.off[:] = ops.select(ops.equal(sc.keep[:], 0), NEG_BITS, 0)
            sc.s[:] = sc.s[:] + ops.bitcast(sc.off[:], f32)
            sc.keepb[:] = _ones(sc.d16, sc)
        _softmax(y, m, l, npv, kind, sc)
        for i in air.sequential(0, coerce_index(sc.order[15])):
            _pass(v, y, coerce_index(sc.order[i]), npv, kind, sc)


def _order(bits):
    """f32 bits as an i32 in the order of the values, and back."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _ones(d16, sc):
    """1.0 where a lane's key - token d16 is in [lo, hi), else 0.0, in bf16;
    compared in i16, whose conversion to bf16 is a vector op."""
    hi, lo = sc.hi16[0:1].broadcast_to(64), sc.lo16[0:1].broadcast_to(64)
    sc.k16[:] = ops.select(d16[:] < hi, ops.select(d16[:] >= lo, 1, 0), 0)
    return ops.cast(sc.k16[:], bf16)


def _softmax(y, m, l, npv, kind, sc):
    """The running max (moved only past LAZY_MAX), the probabilities sc.e, the
    denominator l and, where a max moved, y rescaled."""
    sc.kp.reshape(ROWS, 2, KEYS)[:, 0, :][...] = _order(
        ops.bitcast(sc.s.reshape(ROWS, KEYS)[:, :], i32)
    )
    for r in air.sequential(0, ROWS):
        sc.rk[r : r + 1] = ops.reduce_max(sc.kp[r * 16 : r * 16 + 16])
    sc.mold[:] = m[:]
    sc.t[:] = m[:] + LAZY_MAX
    sc.mi[:] = ops.select(
        sc.rk[:] > _order(ops.bitcast(sc.t[:], i32)),
        _order(sc.rk[:]),
        ops.bitcast(m[:], i32),
    )
    m[:] = ops.bitcast(sc.mi[:], f32)
    sc.xb.reshape(ROWS, KEYS)[...] = ops.maximum(
        ops.cast(
            sc.s.reshape(ROWS, KEYS)[:, :]
            - m[0:8].reshape(ROWS, 1).broadcast_to(ROWS, KEYS),
            bf16,
        ),
        EXP_MIN,
    )
    exp_bf16(sc.e, sc.xb, sc, n=64)
    with ops.branch(kind != 1):
        sc.e[:] = sc.e[:] * sc.keepb[:]
    sc.ep.reshape(ROWS, 2, KEYS)[:, 0, :][...] = sc.e.reshape(ROWS, KEYS)[:, :]
    for r in air.sequential(0, ROWS):
        sc.rs[r : r + 1] = ops.reduce_add(ops.cast(sc.ep[r * 16 : r * 16 + 16], f32))
    sc.mi[:] = ops.select(
        ops.not_equal(ops.bitcast(m[:], i32), ops.bitcast(sc.mold[:], i32)), 1, 0
    )
    sc.flag[0:1] = ops.reduce_max(sc.mi[:])
    with ops.branch(coerce_index(sc.flag[0]) == 0) as same:
        l[:] = l[:] + sc.rs[:]
    with same.otherwise():
        sc.xb[0:16] = ops.maximum(ops.cast(sc.mold[:] - m[:], bf16), EXP_MIN)
        sc.xb[16:32] = 0.0
        exp_bf16(sc.corr, sc.xb, sc, n=32)
        l[:] = ops.cast(sc.corr[0:16], f32) * l[:] + sc.rs[:]
        sc.cv.reshape(ROWS, 8)[...] = (
            sc.corr[0:8].reshape(ROWS, 1).broadcast_to(ROWS, 8)
        )
        for d in air.sequential(0, npv):
            y[d * 64 : d * 64 + 64] = ops.cast(sc.cv[:], f32) * y[d * 64 : d * 64 + 64]


def _pass(v, y, t, npv, kind, sc):
    """y += P V for the rows of token t, or of both tokens (t == 2); in a
    partial block with V's keys token t does not see set to zero first (so a
    non-finite value there is gone too)."""
    with ops.branch(kind != 1):
        sc.kd16[:] = sc.key16[:] - t
        sc.vkeep[:] = _ones(sc.kd16, sc)
        for d in air.sequential(0, npv):
            v[d * 64 : d * 64 + 64] = ops.select(
                ops.not_equal(sc.vkeep[:], 0.0), v[d * 64 : d * 64 + 64], 0.0
            )
    sc.te[:] = sc.e[:] * sc.rows[t * 64 : t * 64 + 64]
    for d in air.sequential(0, npv):
        ops.dot(
            sc.te.reshape(1, 1, 8, 8),
            v[d * 64 : d * 64 + 64].reshape(1, 1, 8, 8),
            acc=y[d * 64 : d * 64 + 64].reshape(1, 1, 8, 8),
            inline=True,
        )


def finish(y, l, o, sc):
    """o [ROWS][DH] = y / l, by one bf16 reciprocal per row; each row's
    output is written 32 contiguous lanes at a time."""
    for r in air.sequential(0, ROWS):
        sc.inv[r : r + 1] = ops.cast(1.0 / l[r : r + 1], bf16)
    sc.ib.reshape(ROWS, 32)[...] = sc.inv[0:8].reshape(ROWS, 1).broadcast_to(ROWS, 32)
    for r in air.sequential(0, ROWS):
        for c in air.sequential(0, D8 // 4):
            o[r * DH + c * 32 : r * DH + c * 32 + 32].reshape(4, 1, 8)[...] = ops.cast(
                y.reshape(D8, ROWS, 8)[c * 4 : c * 4 + 4, r : r + 1, :]
                * ops.cast(sc.ib[r * 32 : r * 32 + 32].reshape(4, 1, 8)[:, :, :], f32),
                bf16,
            )
