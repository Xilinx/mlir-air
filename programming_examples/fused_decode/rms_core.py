# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rms core's RMSNorm and residual add, as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

LANES = 16


def rms_norm(y, x, w, dim, eps, scope, w_off=0, weight_last=False, off=0, heads=1):
    """y = x * w[w_off:] / sqrt(mean(x^2) + eps), on ``heads`` rows of ``dim``
    starting at ``off`` of x and y, each normalized on its own.

    The sum of squares accumulates in f32. The inverse square root is the
    bit-level estimate refined by two Newton steps, in scalar f32. The row is
    scaled as f32(x * w) * r, or with ``weight_last`` as bf16(x * r) * w.
    """
    acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    ss = air.alloc([1], f32, scope=scope)
    bits = air.alloc([1], i32, scope=scope)
    r = air.alloc([1], f32, scope=scope)

    def row(base):
        def at(i):
            return i if isinstance(base, int) and base == 0 else base + i

        ops.fill(acc, 0.0)
        for i in air.sequential(0, dim, LANES):
            xi = ops.cast(x[at(i) : at(i) + LANES], f32)
            acc[:] = ops.fma(xi, xi, acc[:])
        ss[:] = ops.reduce_add(acc[:])
        ss[:] = ss[:] * (1.0 / dim) + eps
        bits[:] = 0x5F3759DF - (ops.bitcast(ss[:], i32) >> 1)
        r[:] = ops.bitcast(bits[:], f32)
        for _ in range(2):
            r[:] = r[:] * (1.5 - ss[:] * 0.5 * r[:] * r[:])
        for i in air.sequential(0, dim, LANES):
            xi = ops.cast(x[at(i) : at(i) + LANES], f32)
            wi = w[w_off + i : w_off + i + LANES]
            if weight_last:
                y[at(i) : at(i) + LANES] = ops.cast(xi * r[0:1], bf16) * wi
            else:
                y[at(i) : at(i) + LANES] = ops.cast(
                    xi * ops.cast(wi, f32) * r[0:1], bf16
                )

    if heads == 1:
        row(off)
    else:
        for h in air.sequential(0, heads):
            row(off + h * dim)
    for buf in (acc, ss, bits, r):
        air.dealloc(buf)


def layer_norm(y, x, w, b, dim, eps, scope, newton=3):
    """y = (x - mean(x)) * r * w + b over ``dim``, r = 1/sqrt(var(x) + eps).

    The mean and variance are taken in f32 and r is the bit-level estimate
    refined by ``newton`` Newton steps, in scalar f32.
    """
    acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    mean = air.alloc([1], f32, scope=scope)
    var = air.alloc([1], f32, scope=scope)
    bits = air.alloc([1], i32, scope=scope)
    r = air.alloc([1], f32, scope=scope)

    def centered(i):
        return ops.cast(x[i : i + LANES], f32) - mean[0:1]

    ops.fill(acc, 0.0)
    for i in air.sequential(0, dim, LANES):
        acc[:] = ops.fma(ops.cast(x[i : i + LANES], f32), 1.0, acc[:])
    mean[:] = ops.reduce_add(acc[:])
    mean[:] = mean[:] * (1.0 / dim)
    ops.fill(acc, 0.0)
    for i in air.sequential(0, dim, LANES):
        z = centered(i)
        acc[:] = acc[:] + z * z
    var[:] = ops.reduce_add(acc[:])
    var[:] = var[:] * (1.0 / dim) + eps
    bits[:] = 0x5F3759DF - (ops.bitcast(var[:], i32) >> 1)
    r[:] = ops.bitcast(bits[:], f32)
    for _ in range(newton):
        r[:] = r[:] * (1.5 - 0.5 * var[:] * r[:] * r[:])
    for i in air.sequential(0, dim, LANES):
        wi = ops.cast(w[i : i + LANES], f32)
        bi = ops.cast(b[i : i + LANES], f32)
        y[i : i + LANES] = ops.cast(centered(i) * r[0:1] * wi + bi, bf16)
    for buf in (acc, mean, var, bits, r):
        air.dealloc(buf)


def residual_add(y, a, b, dim, multiplier=None):
    """y = a + b, or a + bf16(b * multiplier) with the product taken in f32."""
    if multiplier is None:
        y[0:dim] = a[0:dim] + b[0:dim]
        return
    for i in air.sequential(0, dim, LANES):
        scaled = ops.cast(ops.cast(b[i : i + LANES], f32) * multiplier, bf16)
        y[i : i + LANES] = a[i : i + LANES] + scaled
