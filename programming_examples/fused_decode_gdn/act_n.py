# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FP32-accurate exp2 / sigmoid / SiLU of bf16 vectors, 32 lanes (the
FP32-accumulator MAC's width), as air.api ops; the GLU and the Gated DeltaNet
conv use it.

An f32 value is carried as a bf16 pair hi + lo, so that each product is a
bf16 multiply-accumulate into f32."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16, i32

LANES = 32

MAGIC = 12582912.0  # 1.5 * 2^23
L2E_HI = 1.4453125  # bf16(log2 e)
L2E_LO = -0.00262451171875  # bf16(log2 e - L2E_HI)
# 2^f on [-1/2, 1/2]
EXP2_POLY = (1.0, 0.6931471806, 0.2402265070, 0.0555041087, 0.0096181291)
# the x^5 coefficient, 0.0013333558, as its bf16 pair
P5 = (0.00133514404296875, -1.7881393432617188e-06)
# Newton's first guess at 1 / d, d in [1, 2]
R0 = 24.0 / 17.0
R1 = 0.470703125  # bf16(8 / 17)
F_M126 = -0x3D040000  # -126.0's bits


class Scratch:
    """Buffers for one LANES-wide run. A value used more than once is stored
    and read back, so the expression trees after it stay small."""

    def __init__(self, scope):
        def buf(dtype, lanes=LANES):
            return air.alloc([LANES], dtype, scope=scope, vector=lanes)

        # the core's f32 max and 32-bit integer compares are 16 lanes wide
        self.y, self.s, self.n = buf(f32, 16), buf(f32, 16), buf(i16, 16)
        self.p, self.ra = buf(f32), buf(f32)
        self.r = (buf(bf16), buf(bf16))


def _f(x):
    return x if isinstance(x, float) else ops.cast(x, f32)


def split(a):
    """f32 a as the bf16 pair (hi, lo)."""
    h = ops.cast(a, bf16)
    return h, ops.cast(ops.fma(-_f(h), 1.0, a), bf16)


def _store(pair, bufs):
    for value, b in zip(pair, bufs):
        b[:] = value
    return bufs[0][:], bufs[1][:]


def mac2(acc, a, b):
    """acc + a b, a and b pairs, without the lo * lo term."""
    acc = ops.fma(_f(a[0]), _f(b[0]), acc)
    acc = ops.fma(_f(a[0]), _f(b[1]), acc)
    return ops.fma(_f(a[1]), _f(b[0]), acc)


def exp2(sc):
    """sc.p = 2^sc.y, sc.y <= 127; below -126 it flushes to 0."""
    # 16 lanes at a time, one vector per statement
    for h in range(0, LANES, 16):
        y = sc.y[h : h + 16]
        # max(y, -126) as aie_api takes an f32 max: the sign of the difference
        # rounded to bf16 selects between the 32-bit lanes
        below = ops.cast(y + 126.0, bf16) < 0.0
        sc.y[h : h + 16] = ops.bitcast(
            ops.select(below, F_M126, ops.bitcast(y, i32)), f32
        )
        sc.s[h : h + 16] = sc.y[h : h + 16] + MAGIC  # MAGIC + round(y)
        # 2^round(y) is a bf16: its biased exponent, 1 to 254, in the exponent
        # field
        n = ops.bitcast(sc.s[h : h + 16], i32) - (0x4B400000 - 127)
        sc.n[h : h + 16] = ops.cast(ops.minimum(ops.maximum(n, 1), 254), i16)
    y, s = sc.y[:], sc.s[:]
    f = split(y - (s - MAGIC))  # in [-1/2, 1/2]
    p = mac2(EXP2_POLY[4], P5, f)
    for c in reversed(EXP2_POLY[:4]):
        p = mac2(c, split(p), f)
    ph, pl = split(p)
    # exact: pn is a power of two
    pn = _f(ops.bitcast(sc.n[:] << 7, bf16))
    sc.p[:] = ops.fma(_f(pl), pn, _f(ph) * pn)


def sigmoid(x, sc):
    """The f32 sigmoid of bf16 x as its bf16 pair: 2^(-|x| log2 e) and a
    reciprocal by Newton."""
    ax = _f(ops.bitcast(ops.bitcast(x, i16) & 0x7FFF, bf16))
    sc.y[:] = ops.fma(-ax, L2E_LO, ax * -L2E_HI)
    exp2(sc)
    t = sc.p[:]
    ts = split(t)
    d = split(t + 1.0)
    dh, dl = _f(d[0]), _f(d[1])
    r = _store(split(ops.fma(-dh, R1, R0)), sc.r)
    for _ in range(2):
        rh, rl = _f(r[0]), _f(r[1])
        e = ops.fma(-dh, rh, 1.0)
        e = ops.fma(-dh, rl, e)
        e = ops.fma(-dl, rh, e)
        # rh + rl as one bf16 mac
        sc.ra[:] = mac2(ops.fma(rh, 1.0, rl), r, split(e))
        r = _store(split(sc.ra[:]), sc.r)
    # each side split, then chosen by x's sign
    neg = split(mac2(0.0, ts, r))
    return tuple(ops.select(x < 0.0, neg[i], r[i]) for i in range(2))


def silu(x, sc):
    """bf16(x sigmoid(x)) of bf16 x, rounded once."""
    sh, sl = sigmoid(x, sc)
    xf = _f(x)
    return ops.cast(ops.fma(xf, _f(sl), xf * _f(sh)), bf16)


def glu_scratch(scope):
    """The scratch silu_glu takes."""
    return Scratch(scope), Scratch(scope)


def silu_glu(y, x, n, scs):
    """y[0:n] = silu(gate) * up of x = [up n | gate n]. Two runs per step,
    each with its own scratch, so their latencies overlap."""
    for j in air.sequential(0, n, 2 * LANES):
        for k, sc in enumerate(scs):
            i = j + k * LANES
            s = silu(x[n + i : n + i + LANES], sc)
            y[i : i + LANES] = ops.cast(_f(s) * _f(x[i : i + LANES]), bf16)
