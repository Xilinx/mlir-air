# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Q8_0 block GEMV for the LM head, as air.api ops.

A block is 32 rows by 256 columns as the bundle stores it: scales bf16
[8 groups][32 rows], then int8 [256 columns][32 rows]. Per group,
t = sum q x in f32 one column at a time; acc += s t with t as two bf16
limbs, the low one first.

step2 and flush2 take two tokens against each block, decoding its weights
once; acc then holds [token][32].

The block arrives as i16 words."""

from air import api as air
from air.api import ops
from air.api._trace import current_herd
from air.api.types import bf16, f32, i8, i16

from .q4k import _bf, _f, _limbs_mac, _value

ROWS, COLS, GROUPS = 32, 256, 8
Q_AT = GROUPS * ROWS  # in i16 words
BLOCK_BYTES = 8704
BLOCK_DTYPE = i16


class Scratch:
    """A core's working buffers for its blocks, allocated once; a token's
    each its own buffer, so the backend sees they do not overlap."""

    def __init__(self, scope, tokens=1):
        def buf(n, dtype, lanes):
            return air.alloc([n], dtype, scope=scope, vector=lanes)

        self.tokens = tokens
        # each token's x block, its group's columns, and its column sums
        self.xs = [buf(COLS, bf16, 32) for _ in range(tokens)]
        self.xg = [buf(32, bf16, 32) for _ in range(tokens)]
        self.tt = [buf(ROWS, f32, 32) for _ in range(tokens)]
        if tokens > 1:
            # a column's weights, decoded once for both tokens
            self.qc = buf(ROWS, bf16, 32)


def _q(w, at):
    """The 32 int8 weights at word `at`, as bf16 (exact)."""
    return ops.cast(ops.bitcast(w[at : at + 16], i8), bf16)


def _block(w, acc, sc):
    n = sc.tokens
    # columns a trip: one token pipelines best with four, two with one
    u = 4 if n == 1 else 1
    for g in air.sequential(0, GROUPS):
        for t in range(n):
            sc.xg[t][:] = sc.xs[t][32 * g : 32 * g + 32]
            sc.tt[t][:] = 0.0
        for k in air.sequential(0, 32 // u):
            for j in range(u):
                c = u * k + j
                q = _q(w, Q_AT + 16 * (32 * g + c))
                if n > 1:
                    sc.qc[:] = q
                    q = sc.qc[:]
                for t in range(n):
                    x = _f(sc.xg[t][c : c + 1])
                    sc.tt[t][:] = ops.fma(_f(q), x, sc.tt[t][:])
        s = ops.bitcast(w[32 * g : 32 * g + 32], bf16)
        for t in range(n):
            a = acc[ROWS * t : ROWS * t + ROWS]
            a[...] = _limbs_mac(a, sc.tt[t][:], s)


def _step(x, w, acc, cb, d, n, scratch):
    sc = scratch or Scratch(current_herd().private(), n)
    cb = _value(cb)
    for i in air.sequential(0, COLS // 32):
        for t in range(n):
            o = COLS * cb + d * t + 32 * i
            sc.xs[t][32 * i : 32 * i + 32] = x[o : o + 32]
    if isinstance(cb, int):
        if cb == 0:
            acc[0 : n * ROWS] = 0.0
    else:
        with ops.branch(cb == 0):
            acc[0 : n * ROWS] = 0.0
    _block(w, acc, sc)


def step(x, w, acc, cb, scratch=None):
    """acc[0:32] += the block w against x[256 cb :]; cb == 0 starts the row.
    ``scratch``: the core's Scratch, else one allocated here.

    The block's work reads neither x nor cb: x's block is copied in, and acc
    cleared, ahead of it, so a core's call sites share one body."""
    _step(x, w, acc, cb, 0, 1, scratch)


def step2(x, w, acc, cb, d, scratch=None):
    """step for two tokens: x[t d + 256 cb :] into acc[32 t :]. ``scratch``:
    the core's Scratch(scope, 2)."""
    _step(x, w, acc, cb, d, 2, scratch)


def flush(acc, y, tokens=1):
    """y[16 + 32 t :] = token t's row block as bf16, a vector at a time,
    inline where the caller writes it."""
    for t in range(tokens):
        for h in range(0, ROWS, 16):
            at = ROWS * t + h
            y[16 + at : 32 + at] = _bf(acc[at : at + 16])


def flush2(acc, y):
    flush(acc, y, 2)
