# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The ShortConv mixer's core code, as air.api ops on the conv herd's buffers.

mix is the segment-shared [B | C | X | w0 | w1 | w2], each `dim` wide; the stage
tile fills [B | C | X] from its landing buffers and the conv tile computes from
all of it. Each function is one loop so that the shared buffer's lock is taken
once per call on each tile.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32

LANES = 16


def shortconv_stage(lands, mix, land_len):
    """Copy the landing buffers, in order, into mix[0 : len(lands) * land_len]."""
    for i in air.sequential(0, land_len, LANES):
        for w, land in enumerate(lands):
            lo = w * land_len + i
            mix[lo : lo + LANES] = land[i : i + LANES]


def shortconv_compute(mix, st, y, st_new, dim):
    """One step with carried state st = [BX(t-2) | BX(t-1)]:

        bx = B*X;  y = C * (w0*BX(t-2) + w1*BX(t-1) + w2*bx)

    and st_new = [BX(t-1) | bx]. The tap sum accumulates in f32 and is rounded
    once.
    """
    for i in air.sequential(0, dim, LANES):

        def at(buf, k):
            return buf[k * dim + i : k * dim + i + LANES]

        def wide(v):
            return ops.cast(v, f32)

        bx = at(mix, 0) * at(mix, 2)
        acc = wide(at(st, 0)) * wide(at(mix, 3))
        acc = ops.fma(wide(at(st, 1)), wide(at(mix, 4)), acc)
        acc = ops.fma(wide(bx), wide(at(mix, 5)), acc)
        y[i : i + LANES] = at(mix, 1) * ops.cast(acc, bf16)
        st_new[i : i + LANES] = at(st, 1)
        st_new[dim + i : dim + i + LANES] = bx
