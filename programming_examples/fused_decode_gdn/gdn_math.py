# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Elementary functions of the Gated DeltaNet mixer and herd, as air.api ops:
FP32 on 16-lane f32 runs, ~1e-7 relative (aie::exp2<bfloat16> on AIE2P is a
few % off, so they do not use it); bf_*: the faster bf16-MAC sigmoid / SiLU,
~1e-3 relative.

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


# ---- gm::bf: the bf16-MAC sigmoid / SiLU, ~1e-3 relative ----
BF_P0 = 0.0096181291
BF_POLY = (0.0555041087, 0.2402265070, 0.6931471806, 1.0)
BF_L2E_HI = 1.4453125  # bf16(log2 e)
BF_L2E_LO = -0.00262451171875  # log2 e - bf16(log2 e), as bf16
BF_R0 = 24.0 / 17.0
BF_R1 = 0.470703125  # bf16(8 / 17)


class BfScratch:
    """bf_silu's buffers: VL lanes each."""

    def __init__(self, scope):
        def buf(dtype):
            return air.alloc([VL], dtype, scope=scope, vector=VL)

        self.y, self.s, self.f, self.pn = (buf(f32) for _ in range(4))
        self.p, self.t, self.d, self.r, self.e = (buf(bf16) for _ in range(5))


def _bf(x):
    return ops.cast(x, bf16)


def _fl(x):
    return ops.cast(x, f32)


def bf_exp2_neg(y, sc, out):
    """out (bf16) = gm::bf::exp2_neg(y), f32 y <= 0."""
    sc.y[:] = vmax(y, -126.0)
    sc.s[:] = sc.y[:] + MAGIC  # MAGIC + round(y)
    sc.f[:] = sc.y[:] - (sc.s[:] - MAGIC)
    # 2^round(y) from its exponent bits, in the 32-bit lanes (y >= -126)
    sc.pn[:] = ops.bitcast((bits(sc.s[:]) - (0x4B400000 - 127)) << 23, f32)
    sc.p[:] = BF_P0
    for c in BF_POLY:
        sc.p[:] = _bf(ops.fma(_fl(_bf(sc.f[:])), _fl(sc.p[:]), c))
    out[:] = _bf(_fl(sc.p[:]) * _fl(_bf(sc.pn[:])))


def bf_silu(x, sc):
    """gm::bf::silu of bf16 x: bf16(x sigmoid(x)); x is read more than once,
    so a buffer's slice."""
    ax = _fl(abs(x))
    bf_exp2_neg(ops.fma(-ax, BF_L2E_LO, ax * -BF_L2E_HI), sc, sc.t)
    sc.d[:] = _bf(_fl(sc.t[:]) + 1.0)
    d = _fl(sc.d[:])
    sc.r[:] = _bf(ops.fma(-d, BF_R1, BF_R0))
    for _ in range(2):
        r = _fl(sc.r[:])
        sc.e[:] = _bf(ops.fma(-d, r, 1.0))
        sc.r[:] = _bf(ops.fma(r, _fl(sc.e[:]), r))
    sc.e[:] = _bf(_fl(sc.t[:]) * _fl(sc.r[:]))
    sc.e[:] = ops.select(x < 0.0, sc.e[:], sc.r[:])
    return _bf(_fl(x) * _fl(sc.e[:]))
