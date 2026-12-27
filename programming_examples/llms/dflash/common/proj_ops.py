# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The projection core on air.api: one packed Q4 32x256 block
(fused_decode/proj_qmm_pack.py) accumulated into an f32 [row tile 4][token][8],
drained one token per packet. B8 and B16 dequantize the block and contract it
with the mmul; B2 has too few tokens for that and takes a gemv."""

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32, i4, i16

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
    """acc += x @ block^T, x as [k/8][token][8], or as bfp16ebs8 blocks
    [k/8][token group]. A K loop keeps at most four accumulator blocks live:
    B16 takes the row tiles two at a time, B24 one at a time."""
    groups = batch // 8
    loops = groups if (ROWS // 8) % groups == 0 else ROWS // 8
    if x.dtype == bfp16ebs8:
        a = x.reshape(COLS // 8, groups).broadcast_to(loops, COLS // 8, groups)
    else:
        a = x.reshape(COLS // 8, groups, 8, 8).broadcast_to(
            loops, COLS // 8, groups, 8, 8
        )
    ops.dot(
        a,
        s.w.reshape(loops, 4 // loops, COLS // 8, 8, 8),
        acc=acc.reshape(loops, 4 // loops, groups, 8, 8),
        inline=True,
    )


def mm_acc(x, blk, acc, s, batch):
    """acc += x @ block^T for one packed block."""
    dequant(blk, s)
    contract(x, s, acc, batch)
    # A last read of the block holds its lock through the contraction, so the
    # next block's DMA does not run ahead of the weight stream.
    s.hold[:] = blk[0:16]


class ScratchB2:
    """A core's buffers for the two-token gemv: x by token, the group sums of
    x, one group's q as [column][row], the column sums t and the accumulators."""

    def __init__(self, scope):
        self.xt = air.alloc([2, COLS // 32, 32], bf16, scope=scope, vector=32)
        self.xs = air.alloc([2, COLS // 32], bf16, scope=scope, vector=16)
        self.q = air.alloc([COLS * ROWS], bf16, scope=scope, vector=32)
        self.t = air.alloc([2, ROWS], f32, scope=scope, vector=32)
        self.a = air.alloc([2, ROWS], f32, scope=scope, vector=32)
        self.hold = air.alloc([16], bf16, scope=scope, vector=16)

    def buffers(self):
        return (
            self.xt,
            self.xs,
            self.q,
            self.t,
            self.a,
            self.hold,
        )


def mm_acc_b2(x, blk, acc, s, mask=None):
    """acc += x @ block^T for two tokens, which are too few for the mmul. With
    `mask` (a runtime 1, 2 or 3), only the tokens whose bit is set are
    computed; the other's rows are left as they are."""
    if mask is None:
        _gemv_b2(x, blk, acc, s, (0, 1))
        return
    with ops.switch(mask, cases=[1, 2]) as arm:
        _gemv_b2(x, blk, acc, s, (0, 1))
    with arm.case(1):
        _gemv_b2(x, blk, acc, s, (0,))
    with arm.case(2):
        _gemv_b2(x, blk, acc, s, (1,))


def _gemv_b2(x, blk, acc, s, tokens):
    """mm_acc_b2 for the given tokens. Per 32-column group: t = sum of q * x in
    f32, one column at a time, then acc += bf16(t) * scale + min * bf16(sum
    of x)."""
    xt, t, a = s.xt, s.t, s.a
    rows = acc.reshape(ROWS // 8, 2, 8)
    xt.reshape(2, COLS // 8, 8).transpose(1, 0, 2)[...] = x.reshape(COLS // 8, 2, 8)
    for token in tokens:
        a[token, :] = rows[:, token : token + 1, :]
    # The whole block's q in one loop, as [column][row]: two columns of one
    # row half a trip.
    for j in air.sequential(0, COLS // 2):
        for R in range(2):
            at = 512 + R * 1024 + 8 * j
            s.q.reshape(COLS // 2, 2, 2, 16)[j, :, R, :][...] = ops.cast(
                ops.cast(ops.bitcast(blk[at : at + 8], i4), i16, signed=False), bf16
            )
    for g in air.sequential(0, COLS // 32):
        # A chain is taken 8 columns a trip, so that few values are live at once.
        for token in tokens:
            s.xs[token, g : g + 1] = ops.reduce_add(xt[token, g : g + 1, :])
        for seg in range(4):
            for token in tokens:
                v = 0.0 if seg == 0 else t[token, :]
                for c in range(8):
                    k = 8 * seg + c
                    v = ops.fma(
                        ops.cast(
                            s.q[(32 * g + k) * ROWS : (32 * g + k + 1) * ROWS], f32
                        ),
                        ops.cast(xt[token, g, k : k + 1], f32),
                        v,
                    )
                t[token, :] = v
        for token in tokens:
            a[token, :] = ops.fma(
                ops.cast(blk[256 + 32 * g : 256 + 32 * g + 32], f32),
                ops.cast(s.xs[token, g : g + 1], f32),
                ops.fma(
                    ops.cast(ops.cast(t[token, :], bf16), f32),
                    ops.cast(blk[32 * g : 32 * g + 32], f32),
                    a[token, :],
                ),
            )
    for token in tokens:
        rows[:, token : token + 1, :][...] = a[token, :]
    # As mm_acc: hold the block until the last use of what was read from it.
    s.hold[:] = blk[0:16]


def packet(scope, size):
    """A drain packet. Its payload starts 16 elements (32 bytes) in, past the
    header, so it is written 16 lanes at a time; a 32-lane store needs 64."""
    return air.alloc([size], bf16, scope=scope, vector=16)


def flush_token(acc, packet, token, batch):
    """packet[16:48] = token's 32 rows of acc, as bf16: four 8-row runs of
    the accumulator read as one vector."""
    rows = acc.reshape(ROWS // 8, batch, 8)[:, token : token + 1, :]
    packet[16:48] = ops.cast(rows, bf16)
