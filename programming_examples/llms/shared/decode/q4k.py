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

The block arrives as i16 words."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index, materialize_index
from air.api._trace import current_herd
from air.api.types import bf16, f32, i4, i8, i16

ROWS, COLS, GROUPS = 32, 256, 8
QS, S_AT, M_AT = 256, 2304, 2336  # in i16 words
BLOCK_WORDS = 2368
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

    def __init__(self, scope):
        def buf(n, dtype, lanes):
            return air.alloc([n], dtype, scope=scope, vector=lanes)

        # x's block and a group's columns of it
        self.xs, self.xg = buf(COLS, bf16, 32), buf(32, bf16, 32)
        # the limbs of x's group sums
        self.hi, self.lo = buf(16, bf16, 16), buf(16, bf16, 16)
        # the group-sum tree's steps
        self.f, self.a = buf(128, f32, 16), buf(64, f32, 16)
        self.b, self.c, self.tot = buf(32, f32, 16), buf(32, f32, 16), buf(16, f32, 16)
        # a group's nibbles as bf16 and its column sums
        self.qs, self.tt = buf(32 * ROWS, bf16, 64), buf(ROWS, f32, 32)
        # the groups' column sums, and the scale and min paths
        self.ts, self.sm = buf(GROUPS * ROWS, f32, 32), buf(2 * ROWS, f32, 32)


def _group_sums(sc):
    """sc.hi[g], sc.lo[g] = the bf16 limbs of x's group g sum, added as a
    32-lane reduce_add adds: the halves, then 8, 4, 2 and 1 lanes apart; all
    eight groups at once."""
    x = sc.xs.reshape(GROUPS, 2, 16)
    sc.f.reshape(GROUPS, 16)[...] = _f(x[:, 0, :]) + _f(x[:, 1, :])
    f = sc.f.reshape(GROUPS, 2, 8)
    sc.a.reshape(GROUPS, 8)[...] = f[:, 0, :] + f[:, 1, :]
    a = sc.a.reshape(GROUPS, 2, 4)
    sc.b.reshape(GROUPS, 4)[...] = a[:, 0, :] + a[:, 1, :]
    b = sc.b.reshape(GROUPS, 2, 2)
    # (eight more groups of zeros keep the last step a whole vector)
    sc.c[16:32] = 0.0
    sc.c[0:16].reshape(GROUPS, 2)[...] = b[:, 0, :] + b[:, 1, :]
    c = sc.c.reshape(16, 2)
    sc.tot[:] = c[:, 0] + c[:, 1]
    sc.hi[:] = _bf(sc.tot[:])
    sc.lo[:] = _lo(sc.tot[:])


def _col_sums(g, w, sc):
    """sc.ts[32 g : 32 g + 32] = group g's f32 sums of q x over its columns."""
    q = sc.qs.reshape(32, ROWS)
    # the group's columns of x, at offsets known when emitting
    sc.xg[:] = sc.xs[32 * g : 32 * g + 32]
    # 0x4300 | q is bf16(128 + q): two columns a statement, none of them a
    # loop, so a group is one block the backend can pipeline
    for j in range(16):
        at = QS + 256 * g + 16 * j
        nib = ops.cast(ops.bitcast(w[at : at + 16], i4), i16, signed=False)
        sc.qs[64 * j : 64 * j + 64] = _bf(_f(ops.bitcast(nib | 0x4300, bf16)) - 128.0)
    for c in range(32):
        sc.tt[:] = ops.fma(
            _f(q[c, :]), _f(sc.xg[c : c + 1]), 0.0 if c == 0 else sc.tt[:]
        )
    sc.ts[ROWS * g : ROWS * g + ROWS] = sc.tt[:]


def _scale(w, acc, sc):
    """The scale and min paths over the groups, then into acc."""
    s_path, m_path = sc.sm[0:ROWS], sc.sm[ROWS : 2 * ROWS]
    sc.sm[:] = 0.0
    for g in air.sequential(0, GROUPS):
        s_path[...] = _limbs_mac(
            s_path, sc.ts[ROWS * g : ROWS * g + ROWS], _bytes(w[16 * g : 16 * g + 16])
        )
        mv = _f(_bytes(w[128 + 16 * g : 128 + 16 * g + 16]))
        m_path[...] = ops.fma(
            mv, _f(sc.hi[g : g + 1]), ops.fma(mv, _f(sc.lo[g : g + 1]), m_path)
        )
    acc[0:ROWS] = _limbs_mac(
        acc[0:ROWS], s_path, ops.bitcast(w[S_AT : S_AT + 32], bf16)
    )
    acc[ROWS : 2 * ROWS] = _limbs_mac(
        acc[ROWS : 2 * ROWS], m_path, ops.bitcast(w[M_AT : M_AT + 32], bf16)
    )


def step(x, w, acc, cb, x_at=0, scratch=None):
    """acc += the block w against x[256 (cb + x_at) :]; cb == 0 starts the
    row. ``scratch``: the core's Scratch, else one allocated here.

    The block's work is one loop that reads neither x nor cb, so a core that
    calls it from several places shares one body; x's block is copied in, and
    acc cleared, ahead of it."""
    sc = scratch or Scratch(current_herd().private())
    # values, not expressions: the copy computes the offset itself, so the
    # caller is left with nothing to fold
    if not isinstance(cb, int):
        cb = coerce_index(materialize_index(cb))
    if not isinstance(x_at, int):
        x_at = coerce_index(materialize_index(x_at))
    for i in air.sequential(0, COLS // 32):
        at = COLS * (cb + x_at) + 32 * i
        sc.xs[32 * i : 32 * i + 32] = x[at : at + 32]
    if isinstance(cb, int):
        if cb == 0:
            acc[:] = 0.0
    else:
        with ops.branch(cb == 0):
            acc[:] = 0.0
    # one loop over the three stages, each a clean nest of its own
    for stage in air.sequential(0, 3):
        with ops.switch(stage, cases=[0, 1]) as arm:
            _scale(w, acc, sc)
        with arm.case(0):
            _group_sums(sc)
        with arm.case(1):
            for g in air.sequential(0, GROUPS):
                _col_sums(g, w, sc)


def flush(acc, y):
    """y[16:48] = the row block, scale path plus min path, as bf16: a vector
    at a time, inline where the caller writes it."""
    for h in range(0, ROWS, 16):
        y[16 + h : 32 + h] = _bf(acc[h : h + 16] + acc[ROWS + h : ROWS + h + 16])
