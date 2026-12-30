# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Q4_K block GEMV for the decode array, as air.api ops.

A block is 32 rows by 256 columns as the bundle stores it: scales uint8
[8 groups][32 rows], mins the same, nibbles [256 columns][32 rows] (low
nibble the even row), S bf16 [32], M bf16 [32]; w = S s_g q + M m_g. Per
group, t = sum q x in f32 one column at a time; the scale path takes
s_g t and the min path m_g X_g, X_g the group's sum of x as two bf16 limbs;
each f32 that meets a bf16 factor does so as two limbs, the low one first.
The two paths wait in acc[0:32] and acc[32:64] between blocks.

step2 and flush2 take two tokens against each block, decoding its nibbles
once; acc then holds [row group][token][scale path | min path].

The block arrives as i16 words."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index, materialize_index
from air.api._trace import current_herd
from air.api.types import bf16, f32, i4, i8, i16

ROWS, COLS, GROUPS = 32, 256, 8
QS, S_AT, M_AT = 256, 2304, 2336  # in i16 words
BLOCK_WORDS = 2368
BLOCK_BYTES = 2 * BLOCK_WORDS
BLOCK_DTYPE = i16


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


def _lo(a):
    # a - bf16(a) as a multiply-subtract: an f32 subtract can drop a's last bit
    return _bf(ops.fma(-_f(_bf(a)), 1.0, a))


def _limbs_mac(acc, a, b):
    """acc + a b, a f32 as two bf16 limbs, the low one first."""
    return ops.fma(_f(b), _f(_bf(a)), ops.fma(_f(b), _f(_lo(a)), acc))


def _bytes(run):
    return _bf(ops.cast(ops.bitcast(run, i8), i16, signed=False))


class Scratch:
    """A core's working buffers for its blocks, allocated once; each its
    own buffer, so the backend sees they do not overlap."""

    def __init__(self, scope, tokens=1):
        def buf(n, dtype, lanes):
            return air.alloc([n], dtype, scope=scope, vector=lanes)

        n = self.tokens = tokens
        # each token's x block and a group's columns of it
        self.xs, self.xg = buf(n * COLS, bf16, 32), buf(n * 32, bf16, 32)
        # the limbs of x's group sums, token-major
        self.hi, self.lo = buf(16, bf16, 16), buf(16, bf16, 16)
        # the group-sum tree's steps
        self.f, self.a = buf(n * 128, f32, 16), buf(n * 64, f32, 16)
        self.b, self.c = buf(n * 32, f32, 16), buf(32, f32, 16)
        self.tot = buf(16, f32, 16)
        # a group's nibbles as bf16 and each token's column sums
        self.qs, self.tt = buf(32 * ROWS, bf16, 64), buf(n * ROWS, f32, 32)
        # the groups' column sums, and the scale and min paths, token-major
        self.ts, self.sm = buf(n * GROUPS * ROWS, f32, 32), buf(n * 2 * ROWS, f32, 32)
        if n > 1:
            # the row group's paths while its block is worked on
            self.acc = buf(n * 2 * ROWS, f32, 32)
        # the column sums' limbs, and the scales and mins as bf16
        self.th = buf(n * GROUPS * ROWS, bf16, 32)
        self.tl = buf(n * GROUPS * ROWS, bf16, 32)
        self.sv, self.mv = buf(GROUPS * ROWS, bf16, 32), buf(GROUPS * ROWS, bf16, 32)


def _group_sums(sc):
    """sc.hi[g], sc.lo[g] = the bf16 limbs of x's group g sum, added as a
    32-lane reduce_add adds: the halves, then 8, 4, 2 and 1 lanes apart; all
    groups of all tokens at once."""
    ng = GROUPS * sc.tokens
    x = sc.xs.reshape(ng, 2, 16)
    sc.f.reshape(ng, 16)[...] = _f(x[:, 0, :]) + _f(x[:, 1, :])
    f = sc.f.reshape(ng, 2, 8)
    sc.a.reshape(ng, 8)[...] = f[:, 0, :] + f[:, 1, :]
    a = sc.a.reshape(ng, 2, 4)
    sc.b.reshape(ng, 4)[...] = a[:, 0, :] + a[:, 1, :]
    b = sc.b.reshape(ng, 2, 2)
    if ng < 16:
        # (eight more groups of zeros keep the last step a whole vector)
        sc.c[16:32] = 0.0
    sc.c[0 : 2 * ng].reshape(ng, 2)[...] = b[:, 0, :] + b[:, 1, :]
    c = sc.c.reshape(16, 2)
    sc.tot[:] = c[:, 0] + c[:, 1]
    sc.hi[:] = _bf(sc.tot[:])
    sc.lo[:] = _lo(sc.tot[:])


def _col_sums(g, w, sc):
    """sc.ts[t][32 g : 32 g + 32] = group g's f32 sums of q x over its
    columns, for each token t."""
    n = sc.tokens
    q = sc.qs.reshape(32, ROWS)
    # the group's columns of x, at offsets known when emitting
    for t in range(n):
        sc.xg[32 * t : 32 * t + 32] = sc.xs[COLS * t + 32 * g : COLS * t + 32 * g + 32]
    # 0x4300 | q is bf16(128 + q): two columns a statement, none of them a
    # loop, so a group is one block the backend can pipeline
    for j in range(16):
        at = QS + 256 * g + 16 * j
        nib = ops.cast(ops.bitcast(w[at : at + 16], i4), i16, signed=False)
        sc.qs[64 * j : 64 * j + 64] = _bf(_f(ops.bitcast(nib | 0x4300, bf16)) - 128.0)
    for c in range(32):
        for t in range(n):
            tt = sc.tt[ROWS * t : ROWS * t + ROWS]
            tt[...] = ops.fma(
                _f(q[c, :]),
                _f(sc.xg[32 * t + c : 32 * t + c + 1]),
                0.0 if c == 0 else tt,
            )
    for t in range(n):
        at = ROWS * (GROUPS * t + g)
        sc.ts[at : at + ROWS] = sc.tt[ROWS * t : ROWS * t + ROWS]
    if n == 1:
        # the scale paths' operands, here where the loop has room for them
        sc.th[ROWS * g : ROWS * g + ROWS] = _bf(sc.tt[:])
        sc.tl[ROWS * g : ROWS * g + ROWS] = _lo(sc.tt[:])
        _bytes_of(g, w, sc)


def _bytes_of(g, w, sc):
    """Group g's scales and mins as bf16."""
    sc.sv[ROWS * g : ROWS * g + ROWS] = _bytes(w[16 * g : 16 * g + 16])
    sc.mv[ROWS * g : ROWS * g + ROWS] = _bytes(w[128 + 16 * g : 144 + 16 * g])


def _scale(w, acc, sc):
    """The scale and min paths over the groups, then into acc; a token at a
    time, so only its two paths are live across the groups. Their operands
    are ready first, so the paths are four multiply-adds a group."""
    n = sc.tokens
    if n > 1:
        for g in air.sequential(0, GROUPS):
            for t in range(n):
                at = ROWS * (GROUPS * t + g)
                sc.th[at : at + ROWS] = _bf(sc.ts[at : at + ROWS])
                sc.tl[at : at + ROWS] = _lo(sc.ts[at : at + ROWS])
            _bytes_of(g, w, sc)
    sc.sm[:] = 0.0
    S = ops.bitcast(w[S_AT : S_AT + 32], bf16)
    M = ops.bitcast(w[M_AT : M_AT + 32], bf16)
    for t in range(n):
        at = 2 * ROWS * t
        s_path, m_path = sc.sm[at : at + ROWS], sc.sm[at + ROWS : at + 2 * ROWS]
        for g in range(GROUPS):
            r = ROWS * (GROUPS * t + g)
            sv = _f(sc.sv[ROWS * g : ROWS * g + ROWS])
            s_path[...] = ops.fma(
                sv,
                _f(sc.th[r : r + ROWS]),
                ops.fma(sv, _f(sc.tl[r : r + ROWS]), s_path),
            )
            mv = _f(sc.mv[ROWS * g : ROWS * g + ROWS])
            hl = GROUPS * t + g
            m_path[...] = ops.fma(
                mv, _f(sc.hi[hl : hl + 1]), ops.fma(mv, _f(sc.lo[hl : hl + 1]), m_path)
            )
        acc[at : at + ROWS] = _limbs_mac(acc[at : at + ROWS], s_path, S)
        acc[at + ROWS : at + 2 * ROWS] = _limbs_mac(
            acc[at + ROWS : at + 2 * ROWS], m_path, M
        )


def _value(v):
    """v as a value, not an expression: the caller is left with nothing to
    fold."""
    return v if isinstance(v, int) else coerce_index(materialize_index(v))


def _stages(w, acc, sc):
    """One loop over the three stages, each a clean nest of its own."""
    for stage in air.sequential(0, 3):
        with ops.switch(stage, cases=[0, 1]) as arm:
            _scale(w, acc, sc)
        with arm.case(0):
            _group_sums(sc)
        with arm.case(1):
            for g in air.sequential(0, GROUPS):
                _col_sums(g, w, sc)


def step(x, w, acc, cb, x_at=0, scratch=None):
    """acc += the block w against x[256 (cb + x_at) :]; cb == 0 starts the
    row. ``scratch``: the core's Scratch, else one allocated here.

    The block's work is one loop that reads neither x nor cb, so a core that
    calls it from several places shares one body; x's block is copied in, and
    acc cleared, ahead of it."""
    sc = scratch or Scratch(current_herd().private())
    cb, x_at = _value(cb), _value(x_at)
    for i in air.sequential(0, COLS // 32):
        at = COLS * (cb + x_at) + 32 * i
        sc.xs[32 * i : 32 * i + 32] = x[at : at + 32]
    if isinstance(cb, int):
        if cb == 0:
            acc[:] = 0.0
    else:
        with ops.branch(cb == 0):
            acc[:] = 0.0
    _stages(w, acc, sc)


def step2(x, w, acc, cb, K, cb0, rg, scratch=None):
    """step for two tokens: x holds them K apart from column block cb0 on,
    and the block adds to row group rg's slot of acc. ``scratch``: the
    core's Scratch(scope, 2).

    The slot is copied into scratch and back, so the block's loop reads
    neither acc's offset nor x's."""
    sc = scratch or Scratch(current_herd().private(), 2)
    cb, at, rg = _value(cb), _value(cb - cb0), _value(rg)
    for i in air.sequential(0, COLS // 32):
        for t in range(2):
            o = COLS * at + K * t + 32 * i
            sc.xs[COLS * t + 32 * i : COLS * t + 32 * i + 32] = x[o : o + 32]
    slot = 4 * ROWS * rg
    if isinstance(cb, int):
        sc.acc[:] = 0.0 if cb == 0 else acc[slot : slot + 4 * ROWS]
    else:
        with ops.branch(cb == 0) as first:
            sc.acc[:] = 0.0
        with first.otherwise():
            sc.acc[:] = acc[slot : slot + 4 * ROWS]
    _stages(w, sc.acc, sc)
    acc[slot : slot + 4 * ROWS] = sc.acc[:]


def flush(acc, y):
    """y[16:48] = the row block, scale path plus min path, as bf16: a vector
    at a time, inline where the caller writes it."""
    for h in range(0, ROWS, 16):
        y[16 + h : 32 + h] = _bf(acc[h : h + 16] + acc[ROWS + h : ROWS + h + 16])


def flush2(acc, y, rg):
    """flush for two tokens: y[16 + 32 t :] = token t's rows of row group
    rg."""
    rg = _value(rg)
    for t in range(2):
        for h in range(0, ROWS, 16):
            at = 4 * ROWS * rg + 2 * ROWS * t + h
            y[16 + ROWS * t + h : 32 + ROWS * t + h] = _bf(
                acc[at : at + 16] + acc[at + ROWS : at + ROWS + 16]
            )
