# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GDN projection cores' block GEMV, as air.api ops.

A block is 32 rows by 256 columns: a header, then the nibbles as
[row half][group][4][4 column pairs][16 rows][2 columns], so a group's
products run as 32-lane MACs on column pairs against one 32-bit broadcast of
(x_2p, x_2p+1). Each group's row sums s = even + odd lanes are split bf16
hi + lo before their scales.

Q4K block (tagged): sc uint8 [8][32] | m uint8 [8][32] | d bf16 [32] |
dmin bf16 [32] | zeros | TAG; w = d * sc * q + dmin * m. T = sum sc s and
U = sum m X stay in f32 until d and dmin scale them.
Affine block (no tag): bf16 scale and min [8][32]; w = scale * q + min.

x arrives as i32 words, two bf16 each, and the block as i16 words."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i4, i8, i16

ROWS, COLS, GROUPS = 32, 256, 8
TAG = 0x214B3451


def sums_buffer(scope):
    """A block's group sums of x."""
    return air.alloc([16], bf16, scope=scope, vector=16)


def group_sums(xw, sums, at, scope):
    """sums[at + g] = bf16(sum of x's group g)."""
    for g in air.sequential(0, GROUPS):
        x = air.alloc([32], bf16, scope=scope, vector=32)
        x[:] = ops.bitcast(xw[16 * g : 16 * g + 16], bf16)
        sums[at + g : at + g + 1] = ops.reduce_add(x[:])


def _f(v):
    return ops.cast(v, f32)


def _hi(s):
    return ops.cast(s, bf16)


def _lo(s):
    # s - hi as a multiply-subtract: an f32 subtract can drop s's last bit
    return ops.cast(ops.fma(-_f(_hi(s)), 1.0, s), bf16)


def _bf(run):
    return ops.bitcast(run, bf16)


def _bytes(run):
    return ops.cast(ops.cast(ops.bitcast(run, i8), i16, signed=False), bf16)


def _row_sums(xw, w, out, scope):
    """out[32 g : 32 g + 32] = group g's f32 row sums of q x."""
    for g in air.sequential(0, GROUPS):
        # the group's column pairs, each half's 32 lanes side by side
        qs = air.alloc([2 * 16 * 32], bf16, scope=scope, vector=64)
        ts = air.alloc([64], f32, scope=scope, vector=32)
        q, t = qs.reshape(2, 16, 32), ts.reshape(2, 32)
        # 0x4300 | q is bf16(128 + q): two column pairs a trip
        for j in air.sequential(0, 8):
            for R in range(2):
                at_q = 512 + (8 * R + g) * 128 + 16 * j
                nib = ops.cast(ops.bitcast(w[at_q : at_q + 16], i4), i16, signed=False)
                qs[512 * R + 64 * j : 512 * R + 64 * j + 64] = ops.cast(
                    _f(ops.bitcast(nib | 0x4300, bf16)) - 128.0, bf16
                )
        # the two halves' chains hide each other's mac latency
        for p in range(16):
            for R in range(2):
                t[R, :][...] = ops.fma(
                    _f(q[R, p, :]),
                    _f(ops.bitcast(xw[16 * g + p : 16 * g + p + 1], bf16)),
                    0.0 if p == 0 else t[R, :],
                )
        pairs = ts.reshape(32, 2)
        out[ROWS * g : ROWS * g + ROWS] = pairs[:, 0] + pairs[:, 1]


def accumulate(xw, w, y, sums, at, scope):
    """y += the block w times x; sums[at + g] is group g's sum of x. The
    row sums and a Q4K block's T and U live in the block's own scratch."""
    rs = air.alloc([GROUPS * ROWS], f32, scope=scope, vector=32)
    tu = air.alloc([2 * ROWS], f32, scope=scope, vector=32)
    _row_sums(xw, w, rs, scope)
    key = coerce_index(w[510].as_index()) + 65536 * coerce_index(w[511].as_index())
    T, U = tu[0:ROWS], tu[ROWS : 2 * ROWS]
    with ops.branch(key == TAG) as q4k:
        tu[:] = 0.0
        for g in air.sequential(0, GROUPS):
            s = rs[ROWS * g : ROWS * g + ROWS]
            k = _f(_bytes(w[16 * g : 16 * g + 16]))
            T[...] = ops.fma(_f(_lo(s)), k, ops.fma(_f(_hi(s)), k, T))
            # X is a bf16 sum: it has no lo half
            U[...] = ops.fma(
                _f(_bytes(w[128 + 16 * g : 128 + 16 * g + 16])),
                _f(sums[at + g : at + g + 1]),
                U,
            )
        d, dmin = _f(_bf(w[256:288])), _f(_bf(w[288:320]))
        y[:] = ops.fma(
            _f(_lo(U)),
            dmin,
            ops.fma(
                _f(_hi(U)), dmin, ops.fma(_f(_lo(T)), d, ops.fma(_f(_hi(T)), d, y[:]))
            ),
        )
    with q4k.otherwise():
        for g in air.sequential(0, GROUPS):
            s = rs[ROWS * g : ROWS * g + ROWS]
            k = _f(_bf(w[32 * g : 32 * g + 32]))
            y[:] = ops.fma(
                _f(_bf(w[256 + 32 * g : 256 + 32 * g + 32])),
                _f(sums[at + g : at + g + 1]),
                ops.fma(_f(_lo(s)), k, ops.fma(_f(_hi(s)), k, y[:])),
            )
