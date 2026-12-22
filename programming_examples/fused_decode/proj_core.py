# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The projection cores' Q4 block GEMV, as air.api ops.

A block (proj_qmm_pack.py) is [scales | mins | q]: 8 groups of 32 columns
by 32 rows, q in two 16-row halves of nibbles, column by column. Per group,
t = sum of q * x in f32 one column at a time, then
y += bf16(t) * scale + min * bf16(sum of x). Q4_0 blocks have signed
nibbles and no min term."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i4, i16

ROWS, COLS, GROUPS = 32, 256, 8
# Groups decoded and summed per trip; their chains hide each other's mac
# latency.
NG = 2


def sums_buffer(scope):
    """A block's group sums of x."""
    return air.alloc([16], bf16, scope=scope, vector=16)


def group_sums(x, sums, at):
    """sums[at + g] = bf16(sum of x's group g)."""
    for g in range(GROUPS):
        sums[at + g : at + g + 1] = ops.reduce_add(x[32 * g : 32 * g + 32])


def _nibbles(run, signed):
    q = ops.cast(ops.bitcast(run, i4), i16, signed=False)
    if signed:
        q = q - ((q & 8) << 1)
    return ops.cast(q, bf16)


def accumulate(x, w, y, sums, at, signed, scope):
    """y += the block w times x; sums[at + g] is group g's sum of x. The
    scratch lives in the loop over groups, the innermost that uses it."""
    for G in air.sequential(0, GROUPS // NG):

        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=32)

        # NG groups' q, each half's 16 rows of a column side by side
        qs, ts, xs = buf(NG * 32 * ROWS, bf16), buf(NG * ROWS, f32), buf(NG * 32, bf16)
        q, t = qs.reshape(2, NG, 32, 16), ts.reshape(NG, 2, 16)
        xs[:] = x[32 * NG * G : 32 * NG * (G + 1)]
        # two columns of each half a trip
        for j in air.sequential(0, 16 * NG):
            for R in range(2):
                at_q = 512 + R * 1024 + 128 * NG * G + 8 * j
                o = R * NG * 512 + 32 * j
                qs[o : o + 32] = _nibbles(w[at_q : at_q + 8], signed)
        for k in range(32):
            for h in range(NG):
                t[h, :, :][...] = ops.fma(
                    ops.cast(q[:, h, k, :], f32),
                    ops.cast(xs[32 * h + k : 32 * h + k + 1], f32),
                    0.0 if k == 0 else t[h, :, :],
                )
        for h in range(NG):
            g = NG * G + h
            part = ops.fma(
                ops.cast(ops.cast(ts[32 * h : 32 * h + 32], bf16), f32),
                ops.cast(w[32 * g : 32 * g + 32], f32),
                y[:],
            )
            if signed:
                y[:] = part
            else:
                y[:] = ops.fma(
                    ops.cast(w[256 + 32 * g : 256 + 32 * g + 32], f32),
                    ops.cast(sums[at + g : at + g + 1], f32),
                    part,
                )
