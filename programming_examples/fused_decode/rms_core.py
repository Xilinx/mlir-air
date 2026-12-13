# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rms core's RMSNorm and residual add, as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

LANES = 16


def rms_norm(
    y, x, w, dim, eps, scope, w_off=0, weight_last=False, off=0, heads=1, y_off=None
):
    """y = x * w[w_off:] / sqrt(mean(x^2) + eps), on ``heads`` rows of ``dim``
    starting at ``off`` of x and at ``y_off`` (default ``off``) of y, each
    normalized on its own.

    The sum of squares accumulates in f32. The inverse square root is the
    bit-level estimate refined by two Newton steps, in scalar f32. The row is
    scaled as f32(x * w) * r, or with ``weight_last`` as bf16(x * r) * w.
    """
    acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    ss = air.alloc([1], f32, scope=scope)
    bits = air.alloc([1], i32, scope=scope)
    r = air.alloc([1], f32, scope=scope)

    def row(base, y_base):
        if y_base is None:
            y_base = base

        def at(i, b=base):
            return i if isinstance(b, int) and b == 0 else b + i

        _factor(r, slice(None), x, at, dim, eps, acc, ss, bits)
        for i in air.sequential(0, dim, LANES):
            xi = ops.cast(x[at(i) : at(i) + LANES], f32)
            wi = w[w_off + i : w_off + i + LANES]
            if weight_last:
                y[at(i, y_base) : at(i, y_base) + LANES] = (
                    ops.cast(xi * r[0:1], bf16) * wi
                )
            else:
                y[at(i, y_base) : at(i, y_base) + LANES] = ops.cast(
                    xi * ops.cast(wi, f32) * r[0:1], bf16
                )

    if heads == 1:
        row(off, y_off)
    else:
        for h in air.sequential(0, heads):
            row(off + h * dim, None if y_off is None else y_off + h * dim)
    for buf in (acc, ss, bits, r):
        air.dealloc(buf)


def _factor(r, t, x, at, dim, eps, acc, ss, bits):
    """r[t] = rms_norm's 1 / sqrt(mean(x^2) + eps) of the dim elements at(0)."""
    ops.fill(acc, 0.0)
    for i in air.sequential(0, dim, LANES):
        xi = ops.cast(x[at(i) : at(i) + LANES], f32)
        acc[:] = ops.fma(xi, xi, acc[:])
    inv_rms(r, t, dim, eps, acc, ss, bits)


def inv_rms(r, t, dim, eps, acc, ss, bits):
    """r[t] = 1 / sqrt(sum(acc) / dim + eps): acc holds the squares' 16 lane
    sums. The bit-level estimate refined by two Newton steps, in scalar f32."""
    ss[:] = ops.reduce_add(acc[:])
    ss[:] = ss[:] * (1.0 / dim) + eps
    bits[:] = 0x5F3759DF - (ops.bitcast(ss[:], i32) >> 1)
    r[t] = ops.bitcast(bits[:], f32)
    for _ in range(2):
        r[t] = r[t] * (1.5 - ss[:] * 0.5 * r[t] * r[t])


def rms_factor(r, x, dim, eps, acc, ss, bits, off=0, t=0):
    """r[t] = 1 / sqrt(mean(x[off : off + dim]^2) + eps), as rms_norm takes it;
    acc (16 f32), ss (1 f32) and bits (1 i32) are its temporaries."""
    _factor(r, slice(t, t + 1), x, lambda i: off + i, dim, eps, acc, ss, bits)


def split_limbs(v, hi, lo, at, n=LANES):
    """hi[at:], lo[at:] = bf16(v), bf16(v - hi): f32 v as two bf16 limbs."""
    hi[at : at + n] = ops.cast(v, bf16)
    lo[at : at + n] = ops.cast(v - ops.cast(hi[at : at + n], f32), bf16)


def scale_limbs(y, y_at, hi, lo, rh, rl, n, at=0):
    """y[y_at:] = bf16(hi * rh + lo * rh + hi * rl) over n elements of the limbs
    hi, lo from at, with rh, rl the factor's limbs as f32."""
    for i in range(0, n, LANES):
        h = ops.cast(hi[at + i : at + i + LANES], f32)
        o = h * rh
        o = ops.fma(ops.cast(lo[at + i : at + i + LANES], f32), rh, o)
        o = ops.fma(h, rl, o)
        y[y_at + i : y_at + i + LANES] = ops.cast(o, bf16)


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


def rms_inv(inv, x, dim, eps, scope, off=0, t=0):
    """inv[t] = 1 / sqrt(mean(x[off : off + dim]^2) + eps), as the MoE decodes'
    rms_norm takes it: two f32 accumulators over 32-wide steps, the sum divided
    by dim, the native inverse square root."""
    acc = [air.alloc([LANES], f32, scope=scope, vector=LANES) for _ in range(2)]
    for a in acc:
        ops.fill(a, 0.0)
    for i in air.sequential(0, dim, 2 * LANES):
        for a, o in zip(acc, (off + i, off + i + LANES)):
            xi = ops.cast(x[o : o + LANES], f32)
            a[:] = ops.fma(xi, xi, a[:])
    inv[t : t + 1] = ops.reduce_add(acc[0][:] + acc[1][:])
    inv[t : t + 1] = ops.rsqrt(inv[t : t + 1] / float(dim) + eps)
    for a in acc:
        air.dealloc(a)


def rms_apply(y, x, w, inv, n, off=0, w_off=0, t=0):
    """y = bf16(f32(x * w) * inv[t]) over n elements of x and y from off."""
    for i in air.sequential(0, n, LANES):
        xw = ops.cast(x[off + i : off + i + LANES], f32) * ops.cast(
            w[w_off + i : w_off + i + LANES], f32
        )
        y[off + i : off + i + LANES] = ops.cast(xw * inv[t : t + 1], bf16)


def moe_rms_norm(y, x, w, dim, eps, scope):
    """The MoE decodes' RMSNorm: y = bf16(f32(x * w) * rms_inv(x))."""
    inv = air.alloc([1], f32, scope=scope)
    rms_inv(inv, x, dim, eps, scope)
    rms_apply(y, x, w, inv, dim)
    air.dealloc(inv)


def moe_residual_add(y, x, a, dim):
    """The MoE decodes' residual add: x += a, and y a copy of the sum."""
    for i in air.sequential(0, dim, LANES):
        x[i : i + LANES] = x[i : i + LANES] + a[i : i + LANES]
        y[i : i + LANES] = x[i : i + LANES]


def residual_add(y, a, b, dim, multiplier=None):
    """y = a + b, or a + bf16(b * multiplier) with the product taken in f32."""
    if multiplier is None:
        y[0:dim] = a[0:dim] + b[0:dim]
        return
    for i in air.sequential(0, dim, LANES):
        scaled = ops.cast(ops.cast(b[i : i + LANES], f32) * multiplier, bf16)
        y[i : i + LANES] = a[i : i + LANES] + scaled
