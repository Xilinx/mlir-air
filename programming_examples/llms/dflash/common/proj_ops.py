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
    """A core's dequant buffers: the block's weights as [row tile 4][k/8][8][8]
    (the mmul's B blocks), written 32 lanes at a time, and a few elements to
    hold the packed block by."""

    def __init__(self, scope):
        self.w = air.alloc([ROWS * COLS], bf16, scope=scope, vector=32)
        self.hold = air.alloc([16], bf16, scope=scope, vector=16)

    def buffers(self):
        return (self.w, self.hold)


def dequant(blk, s):
    """s.w = q * scale + min for the block, one 8-column block a trip. A nibble
    q is read as the bf16 128 + q, so the fma adds min - 128 * scale. Four
    columns of 16 rows are one assignment, computed 32 lanes at a time (the
    width of s.w); its two 8-row halves go to two row tiles, and the group's
    16 scales and mins are read four times over to span it."""
    tiles = s.w.reshape(ROWS // 8, COLS // 8, 8, 8)
    for R in air.sequential(0, 2):
        for kb in air.sequential(0, COLS // 8):
            off = (kb // 4) * ROWS + R * 16
            se = ops.cast(blk[off : off + 16].broadcast_to(4, 16), f32)
            me = ops.cast(blk[256 + off : 256 + off + 16].broadcast_to(4, 16), f32)
            for h in range(2):
                q = 512 + R * 1024 + kb * 32 + h * 16
                wq = ops.bitcast(
                    ops.cast(ops.bitcast(blk[q : q + 16], i4), i16, signed=False)
                    | 0x4300,
                    bf16,
                )
                tiles[2 * R : 2 * R + 2, kb : kb + 1, 4 * h : 4 * h + 4, :].transpose(
                    2, 1, 0, 3
                )[...] = ops.cast(
                    ops.fma(ops.cast(wq, f32), se, ops.fma(se, -128.0, me)), bf16
                )


def contract(x, s, acc, batch):
    """acc += x @ block^T, x as [k/8][token][8]: four accumulator blocks per
    K loop, so B16 takes the row tiles two at a time."""
    groups = batch // 8
    loops = groups  # each K loop: 4 // groups row tiles x groups token groups
    ops.dot(
        x.reshape(COLS // 8, groups, 8, 8).broadcast_to(loops, COLS // 8, groups, 8, 8),
        s.w.reshape(loops, 4 // loops, COLS // 8, 8, 8),
        acc=acc.reshape(loops, 4 // loops, groups, 8, 8),
        inline=True,
    )


def mm_acc(x, blk, acc, s, batch):
    """acc += x @ block^T for one packed block."""
    dequant(blk, s)
    contract(x, s, acc, batch)
    # A last read of the block holds it until the contraction is done, as the
    # C++ kernel did; released after the dequant, the next block's DMA runs
    # ahead of the weight stream and the decode step is slower.
    s.hold[:] = blk[0:16]


def packet(scope, size):
    """A drain packet. Its payload starts 16 elements in, past the header, so
    it is written 16 lanes at a time: the alignment a wider store would need."""
    return air.alloc([size], bf16, scope=scope, vector=16)


def flush_token(acc, packet, token, batch):
    """packet[16:48] = token's 32 rows of acc, as bf16: four 8-row runs of
    the accumulator read as one vector."""
    rows = acc.reshape(ROWS // 8, batch, 8)[:, token : token + 1, :]
    packet[16:48] = ops.cast(rows, bf16)
