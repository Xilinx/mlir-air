# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The B8/B16 projection core on air.api: one packed Q4 32x256 block
(fused_decode/proj_qmm_pack.py) dequantized and contracted into an f32
accumulator [row tile 4][token][8], drained one token per packet."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i4, i16

ROWS, COLS = 32, 256


class Scratch:
    """A core's dequant buffers: the block's weights as [row half][k/8][8][16
    rows], and one group's scales, mins and min - 128 * scale, four times over."""

    def __init__(self, scope):
        self.w = air.alloc([ROWS * COLS], bf16, scope=scope, vector=64)
        self.se = air.alloc([64], bf16, scope=scope, vector=16)
        self.me = air.alloc([64], bf16, scope=scope, vector=16)
        self.mp = air.alloc([64], f32, scope=scope, vector=64)

    def buffers(self):
        return (self.w, self.se, self.me, self.mp)


def dequant(blk, s):
    """s.w = q * scale + min for the block; a nibble q is read as the bf16
    128 + q, so the fma adds min - 128 * scale."""
    for R in air.sequential(0, 2):
        for g in air.sequential(0, 8):
            off = g * ROWS + R * 16
            for j in range(4):
                s.se[16 * j : 16 * j + 16] = blk[off : off + 16]
                s.me[16 * j : 16 * j + 16] = blk[256 + off : 256 + off + 16]
            s.mp[0:64] = ops.fma(
                ops.cast(s.se[0:64], f32), -128.0, ops.cast(s.me[0:64], f32)
            )
            for c in air.sequential(0, 4):
                for h in range(2):
                    q = 512 + (R * 2048 + g * 256 + c * 64 + h * 32) // 2
                    wq = ops.bitcast(
                        ops.cast(ops.bitcast(blk[q : q + 16], i4), i16, signed=False)
                        | 0x4300,
                        bf16,
                    )
                    at = R * 4096 + g * 512 + c * 128 + h * 64
                    s.w[at : at + 64] = ops.cast(
                        ops.fma(
                            ops.cast(wq, f32), ops.cast(s.se[0:64], f32), s.mp[0:64]
                        ),
                        bf16,
                    )


def mm_acc(x, blk, acc, s, batch):
    """acc += x @ block^T, x as [k/8][token][8]: one row half at a time."""
    dequant(blk, s)
    ops.dot(
        x.reshape(COLS // 8, batch // 8, 8, 8).broadcast_to(
            2, COLS // 8, batch // 8, 8, 8
        ),
        s.w.reshape(2, COLS // 8, 8, 2, 8).transpose(0, 3, 1, 2, 4),
        acc=acc.reshape(2, 2, batch // 8, 8, 8),
        inline=True,
    )
    # A last read of the block holds it until the contraction is done, as the
    # C++ kernel did; released after the dequant, the next block's DMA runs
    # ahead of the weight stream and the decode step is slower.
    s.se[0:16] = blk[0:16]


def packet(scope, size):
    """A drain packet. Its writes are one token's 8 rows of a row tile, so it
    is 8 lanes wide: a wider buffer would write them element by element."""
    return air.alloc([size], bf16, scope=scope, vector=8)


def flush_token(acc, packet, token, batch):
    """packet[16:48] = token's 32 rows of acc, as bf16."""
    for j in range(ROWS // 8):
        at = j * batch * 8 + token * 8
        packet[16 + 8 * j : 24 + 8 * j] = ops.cast(acc[at : at + 8], bf16)
