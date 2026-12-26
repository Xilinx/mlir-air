# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GLU core's gated products, as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16

import act_lut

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


# phi-2: its intermediate size, past which a slice is 1 at its first lane and
# then 0 (the bias input of fc2), and gelu_new's table of bf16 bits
PHI_I = 10240
PHI_SLICE = 256
PHI_LO, PHI_HI, PHI_NEG = 0x3A80, 0x4180, 1793


def phi_gelu(s, idx, t):
    """gelu_new of s's 32 bf16, idx and t i16 / bf16 scratch: x / 2 below
    the table, x or 0 above it, else the table's entry for x's bits."""
    b = ops.bitcast(s[:], i16)
    m = b & 0x7FFF
    idx[:] = m - PHI_LO + ops.select(b < 0, PHI_NEG, 0)
    for h in range(0, LANES, 16):
        t[h : h + 16] = ops.lookup(idx[h : h + 16], act_lut.PHI_GELU)
    big = ops.select(b < 0, 0.0, s[:])
    return ops.select(
        m < PHI_LO,
        ops.cast(ops.cast(s[:], f32) * 0.5, bf16),
        ops.select(m > PHI_HI, big, t[:]),
    )


def phi_glu(y, x, slice_, scope):
    """phi-2's slice slice_ of gelu_new(x[:256] + x[256:]) into y[:256]."""
    s = air.alloc([LANES], bf16, scope=scope, vector=LANES)
    idx = air.alloc([LANES], i16, scope=scope, vector=16)
    t = air.alloc([LANES], bf16, scope=scope, vector=16)
    assert PHI_I % PHI_SLICE == 0
    with ops.switch(slice_ < PHI_I // PHI_SLICE):
        for i in air.sequential(0, PHI_SLICE, LANES):
            s[:] = ops.cast(
                ops.cast(x[i : i + LANES], f32)
                + ops.cast(x[PHI_SLICE + i : PHI_SLICE + i + LANES], f32),
                bf16,
            )
            y[i : i + LANES] = phi_gelu(s, idx, t)
    with ops.switch(slice_ >= PHI_I // PHI_SLICE):
        y[0:PHI_SLICE] = 0.0
        with ops.switch(slice_ < PHI_I // PHI_SLICE + 1):
            y[0:1] = 1.0
    for buf in (s, idx, t):
        air.dealloc(buf)
