# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rms core's RMSNorm and residual add, as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

LANES = 16


def rms_norm(y, x, w, dim, eps, scope, w_off=0, weight_last=False):
    """y = x * w[w_off:] / sqrt(mean(x^2) + eps).

    The sum of squares accumulates in f32. The inverse square root is the
    bit-level estimate refined by two Newton steps, in scalar f32. The row is
    scaled as f32(x * w) * r, or with ``weight_last`` as bf16(x * r) * w.
    """
    acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    ss = air.alloc([1], f32, scope=scope)
    bits = air.alloc([1], i32, scope=scope)
    r = air.alloc([1], f32, scope=scope)
    ops.fill(acc, 0.0)
    for i in air.sequential(0, dim, LANES):
        xi = ops.cast(x[i : i + LANES], f32)
        acc[:] = ops.fma(xi, xi, acc[:])
    ss[:] = ops.reduce_add(acc[:])
    ss[:] = ss[:] * (1.0 / dim) + eps
    bits[:] = 0x5F3759DF - (ops.bitcast(ss[:], i32) >> 1)
    r[:] = ops.bitcast(bits[:], f32)
    for _ in range(2):
        r[:] = r[:] * (1.5 - ss[:] * 0.5 * r[:] * r[:])
    for i in air.sequential(0, dim, LANES):
        xi = ops.cast(x[i : i + LANES], f32)
        wi = w[w_off + i : w_off + i + LANES]
        if weight_last:
            y[i : i + LANES] = ops.cast(xi * r[0:1], bf16) * wi
        else:
            y[i : i + LANES] = ops.cast(xi * ops.cast(wi, f32) * r[0:1], bf16)
    for buf in (acc, ss, bits, r):
        air.dealloc(buf)


def residual_add(y, a, b, dim, multiplier=None):
    """y = a + b, or a + bf16(b * multiplier) with the product taken in f32."""
    if multiplier is None:
        y[0:dim] = a[0:dim] + b[0:dim]
        return
    for i in air.sequential(0, dim, LANES):
        scaled = ops.cast(ops.cast(b[i : i + LANES], f32) * multiplier, bf16)
        y[i : i + LANES] = a[i : i + LANES] + scaled
