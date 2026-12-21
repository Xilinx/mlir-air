# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""kernels/gdn_math.h's gm::*_v, FP32 on 16-lane f32 runs, as air.api ops.

An f32 multiply is emulated on the cores, and so are f32 min, max and
compare: the sign of the difference rounded to bf16 picks between the 32-bit
lanes."""

import numpy as np

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16, i32

VL = 16
MAGIC = 12582912.0  # 1.5 * 2^23
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
INV_SEED = 0x7EF311C3
EXP_POLY = (1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0)
LOG1P_POLY = (1.0 / 15, 1.0 / 13, 1.0 / 11, 1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3, 1.0)


class Scratch:
    """A core's buffers for one VL-wide run: a value used more than once is
    stored and read back, so the expressions after it stay small."""

    def __init__(self, scope):
        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=n)

        self.x, self.y, self.s, self.f, self.p = (buf(VL, f32) for _ in range(5))
        self.r, self.d, self.t, self.e, self.o = (buf(VL, f32) for _ in range(5))
        # the exponent shift is legal on 32 i16 lanes only: the upper 16 are
        # unused
        self.n = air.alloc([2 * VL], i16, scope=scope, vector=VL)
        self.pn = buf(2 * VL, bf16)


def bits(x):
    """x's 32 bits: of an f32 expression, or of a constant."""
    if isinstance(x, float):
        return int(np.float32(x).view(np.int32))
    return ops.bitcast(x, i32)


def vmin(a, b):
    """aie::min of f32: b where bf16(a - b) >= 0."""
    return ops.bitcast(ops.select(ops.cast(a - b, bf16) >= 0.0, bits(b), bits(a)), f32)


def vmax(a, b):
    """aie::max of f32: b where bf16(a - b) < 0."""
    return ops.bitcast(ops.select(ops.cast(a - b, bf16) < 0.0, bits(b), bits(a)), f32)


def exp_v(x, sc, out):
    """out = gm::exp_v(x): range reduction, a degree-7 polynomial and
    exponent bits."""
    sc.x[:] = vmin(x, 88.0)
    sc.x[:] = vmax(sc.x[:], -87.0)
    sc.y[:] = sc.x[:] * LOG2E
    sc.s[:] = sc.y[:] + MAGIC  # MAGIC + round(y)
    sc.f[:] = (sc.y[:] - (sc.s[:] - MAGIC)) * LN2
    sc.p[:] = sc.f[:] * EXP_POLY[0] + EXP_POLY[1]
    for c in EXP_POLY[2:]:
        sc.p[:] = sc.p[:] * sc.f[:] + c
    # 2^round(y) is a bf16: its biased exponent in the exponent field
    n = bits(sc.s[:]) - (0x4B400000 - 127)
    sc.n[0:VL] = ops.cast(ops.minimum(ops.maximum(n, 1), 254), i16)
    sc.pn[:] = ops.bitcast(sc.n[:] << 7, bf16)
    out[:] = sc.p[:] * ops.cast(sc.pn[0:VL], f32)


def inv_v(d, sc, out):
    """out = gm::inv_v(d) = 1 / d, d > 0: a bit-trick seed and three Newton
    steps."""
    sc.r[:] = ops.bitcast(INV_SEED - bits(d), f32)
    sc.d[:] = d
    for _ in range(3):
        sc.r[:] = sc.r[:] * (2.0 - sc.d[:] * sc.r[:])
    out[:] = sc.r[:]


def log1p_v(u, r, sc, out):
    """out = gm::log1p_v(u), u in [0, 1], given r = 1 / (u + 2)."""
    sc.s[:] = u * r
    sc.f[:] = sc.s[:] * sc.s[:]
    sc.p[:] = sc.f[:] * LOG1P_POLY[0] + LOG1P_POLY[1]
    for c in LOG1P_POLY[2:]:
        sc.p[:] = sc.p[:] * sc.f[:] + c
    out[:] = (sc.s[:] * sc.p[:]) * 2.0


def sigmoid_tail(x, e, r):
    """gm::sigmoid_v(x) given e = exp(-|x|) and r = 1 / (1 + e)."""
    return ops.bitcast(ops.select(ops.cast(x, bf16) < 0.0, bits(e * r), bits(r)), f32)


def sigmoid_v(x, sc, out):
    """out = gm::sigmoid_v(x)."""
    exp_v(vmin(x, 0.0 - x), sc, sc.e)
    inv_v(sc.e[:] + 1.0, sc, sc.t)
    out[:] = sigmoid_tail(x, sc.e[:], sc.t[:])
