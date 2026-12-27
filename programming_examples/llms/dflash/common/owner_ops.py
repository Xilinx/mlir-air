# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The residual owners' row ops, as air.api ops.

An owner holds `rows` residual rows of `dim` elements back to back.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

from rms_core import LANES, inv_rms, rms_factor, scale_limbs, split_limbs

# Elements of x * w staged as two bf16 limbs before they are scaled.
STAGE = 64


class OwnerScratch:
    """The ops' temporaries, allocated once per core: an owner's L1 is full."""

    def __init__(self, scope):
        self.r = air.alloc([LANES], f32, scope=scope, vector=LANES)
        self.acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
        self.ss = air.alloc([1], f32, scope=scope)
        self.bits = air.alloc([1], i32, scope=scope)
        self.f_hi = air.alloc([LANES], bf16, scope=scope, vector=LANES)
        self.f_lo = air.alloc([LANES], bf16, scope=scope, vector=LANES)
        self.t_hi = air.alloc([STAGE], bf16, scope=scope, vector=LANES)
        self.t_lo = air.alloc([STAGE], bf16, scope=scope, vector=LANES)

    def free(self):
        for buf in reversed(vars(self).values()):
            air.dealloc(buf)


def owner_factors(tmp, xb, rows, dim, eps):
    """tmp.f_hi, tmp.f_lo = the bf16 limbs of each row's RMSNorm factor."""
    ops.fill(tmp.r, 0.0)
    for row in air.sequential(0, rows):
        rms_factor(tmp.r, xb, dim, eps, tmp.acc, tmp.ss, tmp.bits, row * dim, row)
    split_limbs(tmp.r[:], tmp.f_hi, tmp.f_lo, 0)


def owner_norm_chunk(tmp, y, xb, w, rows, dim, chunk, width):
    """y[row] = xb[row] * w * factor over the width elements of chunk `chunk`,
    each row's width elements back to back in y."""
    for row in air.sequential(0, rows):
        rh = ops.cast(tmp.f_hi[row : row + 1], f32)
        rl = ops.cast(tmp.f_lo[row : row + 1], f32)
        for j in air.sequential(0, width, STAGE):
            x_at = row * dim + chunk * width + j
            w_at = chunk * width + j
            for i in range(0, STAGE, LANES):
                xw = ops.cast(xb[x_at + i : x_at + i + LANES], f32) * ops.cast(
                    w[w_at + i : w_at + i + LANES], f32
                )
                split_limbs(xw, tmp.t_hi, tmp.t_lo, i)
            scale_limbs(y, row * width + j, tmp.t_hi, tmp.t_lo, rh, rl, STAGE)


def owner_norm_tiles(tmp, y, xb, w, dim, chunk, width):
    """owner_norm_chunk of eight rows, stored as y's [width / 8][8 rows][8]
    tiles. Each 32-wide piece of a row stays in registers from the product to
    the store, so y needs vector=32 for the f32 steps to run 32 lanes wide."""
    tiles = y.reshape(width // 8, 8, 8)
    for row in air.sequential(0, 8):
        rh = ops.cast(tmp.f_hi[row : row + 1], f32)
        rl = ops.cast(tmp.f_lo[row : row + 1], f32)
        for j in range(0, width, 32):
            x_at = row * dim + chunk * width + j
            w_at = chunk * width + j
            xw = ops.cast(xb[x_at : x_at + 32], f32) * ops.cast(
                w[w_at : w_at + 32], f32
            )
            hi = ops.cast(ops.cast(xw, bf16), f32)
            lo = ops.cast(ops.cast(xw - hi, bf16), f32)
            tiles[j // 8 : j // 8 + 4, row : row + 1, :][...] = ops.cast(
                ops.fma(hi, rl, ops.fma(lo, rh, hi * rh)), bf16
            )


def owner_accumulate(xb, update, rows, dim, chunk, width):
    """xb[row] += update[row] over the width elements of chunk `chunk`."""
    for row in air.sequential(0, rows):
        for j in air.sequential(0, width, LANES):
            at = row * dim + chunk * width + j
            u = row * width + j
            xb[at : at + LANES] = xb[at : at + LANES] + update[u : u + LANES]


def owner_copy(dst, d_at, src, s_at, n, step=2 * LANES):
    """dst[d_at : d_at + n] = src[s_at : s_at + n], `step` elements at a time.
    A step of 64 pipelines the loads and stores."""
    for j in air.sequential(0, n, step):
        dst[d_at + j : d_at + j + step] = src[s_at + j : s_at + j + step]


def owner_accumulate_weighted(xb, update, w, rows, dim, chunk, width):
    """xb[row] += update[row] * w over the width elements of chunk `chunk`,
    the product and the sum in f32."""
    for row in air.sequential(0, rows):
        for j in air.sequential(0, width, LANES):
            at = row * dim + chunk * width + j
            u = row * width + j
            w_at = chunk * width + j
            uw = ops.cast(update[u : u + LANES], f32) * ops.cast(
                w[w_at : w_at + LANES], f32
            )
            xb[at : at + LANES] = ops.cast(
                uw + ops.cast(xb[at : at + LANES], f32), bf16
            )


def owner_raw_chunk(y, xb, rows, dim, chunk, width):
    """y[row] = xb[row] over the width elements of chunk `chunk`."""
    for row in air.sequential(0, rows):
        owner_copy(y, row * width, xb, row * dim + chunk * width, width)


def slab_factors(tmp, slab, rows, dim, width, eps):
    """owner_factors of a slab laid out [chunk][row][width]."""
    ops.fill(tmp.r, 0.0)
    for row in air.sequential(0, rows):
        ops.fill(tmp.acc, 0.0)
        for c in air.sequential(0, dim // width):
            for j in air.sequential(0, width, LANES):
                at = (c * rows + row) * width + j
                xi = ops.cast(slab[at : at + LANES], f32)
                tmp.acc[:] = ops.fma(xi, xi, tmp.acc[:])
        inv_rms(tmp.r, slice(row, row + 1), dim, eps, tmp.acc, tmp.ss, tmp.bits)
    split_limbs(tmp.r[:], tmp.f_hi, tmp.f_lo, 0)


def slab_norm_chunk(tmp, y, slab, rows, chunk, width):
    """y[row] = slab[chunk][row] * factor, without a weight."""
    for row in air.sequential(0, rows):
        rh = ops.cast(tmp.f_hi[row : row + 1], f32)
        rl = ops.cast(tmp.f_lo[row : row + 1], f32)
        for j in air.sequential(0, width, LANES):
            at = (chunk * rows + row) * width + j
            h = ops.cast(slab[at : at + LANES], f32)
            o = ops.fma(h, rl, h * rh)
            y[row * width + j : row * width + j + LANES] = ops.cast(o, bf16)
