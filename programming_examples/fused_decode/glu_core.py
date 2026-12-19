# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GLU core's SiLU-gated product, as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16

# Two 32-lane chains per step overlap their latencies.
LANES = 32
UNROLL = 2

# bf16 constants of the exp2 mantissa correction and the log2(e) split.
L2E_HI = -1.4453125
L2E_LO = 0.00262451171875
C0 = 1.4375
C1 = -0.66796875
C2 = 0.2255859375


def silu(g):
    """SiLU of bf16 g. For a = |g|, sigmoid(a) = 0.5 (1 + tanh(a / 2)) and
    sigmoid(-a) = exp(-a) sigmoid(a), exp from exp2 with its mantissa
    corrected by a quadratic."""
    a = abs(g)
    tv = ops.cast(ops.tanh(ops.cast(a * 0.5, f32)), bf16)
    sp = (tv + 1.0) * 0.5
    af = ops.cast(a, f32)
    e = ops.cast(ops.exp2(ops.fma(af, L2E_LO, af * L2E_HI)), bf16)
    m = ops.bitcast((ops.bitcast(e, i16) & 0x007F) | 0x3F80, bf16)
    mf = ops.cast(m, f32)
    c = ops.cast(ops.fma(mf, C2, C1), bf16)
    c = ops.cast(ops.fma(ops.cast(c, f32), mf, C0), bf16)
    sn = e * c * sp
    return g * ops.select(g < 0.0, sn, sp)


def silu_glu(y, y_at, x, up_at, gate_at, n):
    """y[y_at:] = silu(gate) * up over n elements of x's up and gate."""
    for j in air.sequential(0, n, UNROLL * LANES):
        for k in range(0, UNROLL * LANES, LANES):
            i = j + k
            g = x[gate_at + i : gate_at + i + LANES]
            y[y_at + i : y_at + i + LANES] = silu(g) * x[up_at + i : up_at + i + LANES]


def lut_glu(act, y, y_at, x, up_at, gate_at, n):
    """y[y_at:] = act(gate) * up over n elements of x's up and gate, act an
    ops.Lut."""
    for i in air.sequential(0, n, 16):
        g = ops.linear_approx(x[gate_at + i : gate_at + i + 16], act)
        y[y_at + i : y_at + i + 16] = g * x[up_at + i : up_at + i + 16]
