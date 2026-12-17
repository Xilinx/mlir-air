# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The context prepass cores' arithmetic on air.api: the hidden and K-head
RMSNorms, RoPE of the K heads and DFlare's layer fusion. Everything is f32 and
rounds to bf16 only where noted."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

LANES = 16
WIDE = 32
HEAD = 128


class Scratch:
    """A core's temporaries: the square sums' lanes and the scalar steps of
    the inverse square root, and with ``key`` one rotated K-head half."""

    def __init__(self, scope, key=False):
        self.acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
        self.ss = air.alloc([1], f32, scope=scope)
        self.half = air.alloc([1], f32, scope=scope)
        self.bits = air.alloc([1], i32, scope=scope)
        self.r = air.alloc([1], f32, scope=scope)
        if key:
            self.left = air.alloc([WIDE], f32, scope=scope, vector=WIDE)
            self.right = air.alloc([WIDE], f32, scope=scope, vector=WIDE)


def inv_rms(x, off, n, s):
    """s.r = 1 / sqrt(mean(x[off : off + n]^2) + 1e-6): the bit-level
    estimate refined by three Newton steps, in scalar f32."""
    ops.fill(s.acc, 0.0)
    for i in air.sequential(0, n, LANES):
        xi = x[off + i : off + i + LANES]
        s.acc[:] = s.acc[:] + xi * xi
    s.ss[:] = ops.reduce_add(s.acc[:])
    s.ss[:] = s.ss[:] / float(n) + 1.0e-6
    s.half[:] = s.ss[:] * 0.5
    s.bits[:] = 0x5F3759DF - ops.bitcast(s.ss[:], i32) / 2
    s.r[:] = ops.bitcast(s.bits[:], f32)
    for _ in range(3):
        s.r[:] = s.r[:] * (1.5 - s.half[:] * s.r[:] * s.r[:])


def norm(y, x, w, n, s, w_off=0):
    """y = bf16(x * r * w[w_off:]) over n elements, r as inv_rms."""
    inv_rms(x, 0, n, s)
    for j in air.sequential(0, n, LANES):
        y[j : j + LANES] = ops.cast(
            x[j : j + LANES] * s.r[0:1] * w[w_off + j : w_off + j + LANES], bf16
        )


def key_head(out, o, key, k, w, w_off, lut, l_off, s):
    """One K head of 128 at key[k:], normalized with the weights at w[w_off:]
    and rotated by the half-split RoPE with cosines lut[l_off:][:64] and sines
    after them, into out[o:]. out may be key at the same offset: both halves
    are read before either is written."""
    inv_rms(key, k, HEAD, s)
    half = HEAD // 2
    for j in air.sequential(0, half, WIDE):
        s.left[:] = (
            key[k + j : k + j + WIDE] * s.r[0:1] * w[w_off + j : w_off + j + WIDE]
        )
        s.right[:] = (
            key[k + half + j : k + half + j + WIDE]
            * s.r[0:1]
            * w[w_off + half + j : w_off + half + j + WIDE]
        )
        cos = lut[l_off + j : l_off + j + WIDE]
        sin = lut[l_off + half + j : l_off + half + j + WIDE]
        out[o + j : o + j + WIDE] = s.left[:] * cos - s.right[:] * sin
        out[o + half + j : o + half + j + WIDE] = s.right[:] * cos + s.left[:] * sin


def project(x, w, c, k, n):
    """c += x @ w for one 8-row chunk: x as [k/8][8][8] (row blocks), w as
    [n/8][k/8][8][8] and c as [n/8][8][8], f32. Four accumulator blocks per K
    loop."""
    groups = n // 32
    ops.dot(
        x.reshape(k // 8, 1, 8, 8).broadcast_to(groups, k // 8, 1, 8, 8),
        w.reshape(groups, 4, k // 8, 8, 8),
        acc=c.reshape(groups, 4, 1, 8, 8),
        inline=True,
    )


def fuse_tap(acc, tap, params, index, n, coef, last=False):
    """acc += tap * bf16(params[index]) over n elements, f32 sums of exact
    products; with ``last`` the sums then round to bf16, as the bf16 einsum
    does. coef is a one-element bf16 buffer."""
    coef[:] = ops.cast(params[index : index + 1], bf16)
    for j in air.sequential(0, n, WIDE):
        v = ops.fma(
            ops.cast(tap[j : j + WIDE], f32),
            ops.cast(coef[0:1], f32),
            acc[j : j + WIDE],
        )
        acc[j : j + WIDE] = ops.cast(ops.cast(v, bf16), f32) if last else v
