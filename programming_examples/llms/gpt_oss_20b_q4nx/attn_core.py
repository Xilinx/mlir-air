# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS decode attention with sinks, as air.api ops (FastFlowLM GPTOSS
attn_qk / attn_kv): a unit is 16 query heads, two kv heads of eight, against
16-key blocks; q k in bf16 products, the rest in bfp16 ones. Layouts:
  q  [kv head][DH / 8][8 heads][8], then the 16 sinks
  k  [kv head][DH / 8][key half][8 keys][8]   (as streamed)
  v  [key half][kv head][DH / 8][8 keys][8]   (as streamed)
  s  [kv head][key half][8 heads][8 keys], then as f32 the corrections, the
     running max and the softmax denominator l
  y  [kv head][DH / 8][8 heads][8] f32, and o the same in bf16
A block's max is taken over all of its keys, in reach or not, and the keys
out of reach get probability 0; a block without a key in reach hands over
zeros and corrections of 1. The sinks seed the running max and join the
denominator at the end. The qk core keeps l, which takes nothing but the
scores and corrections, and hands it over with them; the kv core keeps y.
The cores round toward -inf."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i8, i16, i32

import act_lut
import decode_attn_ops as DA

DH, HEADS, KV, HG, KEYS = 64, 16, 2, 8, 16
SN = HEADS * KEYS
# the scores, then 16 f32 each of corrections, running max and l
S_BLK = SN + 96
SCALE = 0.125
# y's dh tiles a block product takes at once
TILES = 4


# getInvBf16's mantissas as values: at 128 + m, 1 + inv(m) / 128
INV_VAL = ops.Lut(
    [0.0] * 128 + [1.0 + e / 128.0 for e in act_lut.INV_MANT_ENTRIES],
    step_bits=0,
    dtype=bf16,
    name="inv_val_lut",
)


def _f(x):
    return ops.cast(x, f32)


def _bf(x):
    return ops.cast(x, bf16)


class Scratch:
    """A core's temporaries, for the qk core or the kv core."""

    # views of slraw, rebuilt from it
    view_names = ("sl", "c2", "m2", "l2")

    def __init__(self, scope, role):
        def buf(n, dtype, width):
            return air.alloc([n], dtype, scope=scope, vector=width)

        if role == "qk":
            self.scale = SCALE
            self.acc = buf(KV * 128, f32, 32)  # [kv head][key quarter][8][4]
            self.sv = buf(SN, bf16, 32)
            self.e = buf(SN, bf16, 16)
            self.vm = buf(16, bf16, 16)
            self.ec = buf(16, bf16, 16)
            self.ecf = buf(16, f32, 16)
            self.simg = buf(S_BLK, bf16, 32)
            self.ones = buf(128, bf16, 32)
            ops.fill(self.ones, 1.0)
            self.sums = buf(HEADS * 8, f32, 32)
            # l over 32 lanes, as a 16-lane f32 product is far slower: the
            # heads' sums and corrections, then zeros
            self.s32 = buf(32, f32, 8)
            ops.fill(self.s32, 0.0)
            self.c32 = buf(32, f32, 16)
            ops.fill(self.c32, 0.0)
            self.l = buf(32, f32, 32)
            # per score lane: the key + 1
            keys = buf(16, bf16, 16)
            keys[0:1] = 1.0
            for n in (1, 2, 4, 8):
                keys[n : 2 * n] = keys[0:n] + float(n)
            self.pos = keys
            self.vi = buf(16, i16, 16)
            self.hi = buf(16, bf16, 16)
            self.lo = buf(16, bf16, 16)
            self.lob = buf(16, i32, 16)
            self.att = buf(16, i32, 16)
        else:
            # s as read
            self.slraw = air.alloc([2 * S_BLK], i8, scope=scope)
            self._views()
            self.corrf = buf(HEADS * 8, f32, 32)
            # getInvBf16's operands and steps
            self.lf = buf(16, f32, 16)
            self.es = buf(16, bf16, 16)
            self.ib = buf(16, i32, 16)
            self.im = buf(16, bf16, 16)
            self.inv = buf(16, bf16, 16)
            self.invb = buf(HEADS * 8, bf16, 32)

    def _views(self):
        self.sl = self.slraw.view_as(bf16, [S_BLK], vector=32)
        self.c2 = self.slraw.view_as(f32, [16], at=2 * SN, vector=16)
        self.m2 = self.slraw.view_as(f32, [16], at=2 * SN + 64, vector=16)
        self.l2 = self.slraw.view_as(f32, [16], at=2 * SN + 128, vector=16)


def qk_blk(q, k, m, s, blk, length, window, sc, tok=None):
    """Block blk's scores against the 16 heads, then the online softmax step:
    s = exp(score - running max) of the keys in reach of a context of length
    keys (the last window of them, window > 0), and behind them the
    corrections exp(old max - new max), the new max and l = l c + the heads'
    score sums. The first block seeds the running max m (f32) with the sinks
    and l with zero. tok is s's (empty, full) pair, held for the copy into
    s."""
    blk, length, window = (coerce_index(x) for x in (blk, length, window))
    with ops.switch(blk < 1):
        m[0:16] = _f(q[HEADS * DH : HEADS * DH + 16])
        ops.fill(sc.l, 0.0)
    # the first key in reach
    sc.lob[:] = 0
    with ops.switch(window > 0):
        with ops.switch(length > window):
            sc.lob[:] = length - window
    lo = coerce_index(sc.lob[0].as_index())
    sc.att[:] = 0
    with ops.switch(length - blk * KEYS > 0):
        with ops.switch(lo - blk * KEYS < KEYS):
            sc.att[:] = 1
    with ops.switch(coerce_index(sc.att[0].as_index()) > 0) as reach:
        sc.vi[:] = KEYS
        with ops.switch(length - blk * KEYS < KEYS):
            sc.vi[:] = length - blk * KEYS
        sc.hi[:] = ops.cast(sc.vi[:], bf16)
        sc.vi[:] = 0
        with ops.switch(lo - blk * KEYS > 0):
            sc.vi[:] = lo - blk * KEYS
        sc.lo[:] = ops.cast(sc.vi[:], bf16)
        for g in range(KV):
            # S = Q K^T in bf16 products, [key quarter][head][key]
            acc = sc.acc[128 * g : 128 * g + 128]
            acc[...] = 0.0
            ops.dot(
                q[g * DH * HG : (g + 1) * DH * HG].reshape(DH // 8, 1, HG, 8),
                k[g * DH * KEYS : (g + 1) * DH * KEYS]
                .reshape(DH // 8, 4, 4, 8)
                .transpose(1, 0, 3, 2),
                acc=acc.reshape(4, 1, HG, 4),
                inline=True,
            )
            sc.sv[128 * g : 128 * g + 128].reshape(HG, 4, 4)[...] = DA._scaled(
                _bf(acc.reshape(4, HG, 4).transpose(1, 0, 2)), sc
            )
        # each head's max over its block, then with the running max
        for h in range(HEADS):
            sc.vm[h : h + 1] = ops.reduce_max(sc.sv[16 * h : 16 * h + 16])
        sc.vm[:] = ops.maximum(sc.vm[:], _bf(m[0:16]))
        for h in range(HEADS):
            # a score is at most the max: the upper clamp never binds
            x = ops.maximum(
                DA._sub(sc.sv[16 * h : 16 * h + 16], sc.vm[h : h + 1]), -87.0
            )
            sc.e[16 * h : 16 * h + 16] = ops.select(
                sc.pos[:] <= sc.hi[:],
                ops.select(sc.pos[:] > sc.lo[:], _bf(DA.exp_lut(x)), 0.0),
                0.0,
            )
        sc.ec[:] = ops.maximum(DA._sub(_bf(m[0:16]), sc.vm[:]), -87.0)
        sc.ecf[:] = DA.exp_lut(sc.ec[:])
        m[0:16] = _f(sc.vm[:])
        # [kv head][key half][head][key]
        sc.simg[0:SN].reshape(KV, 2, HG, 8)[...] = sc.e.reshape(KV, HG, 2, 8).transpose(
            0, 2, 1, 3
        )
    with reach.otherwise():
        sc.simg[0:SN] = 0.0
        sc.ecf[:] = 1.0
    # the sums as a block product with ones: every lane of a head's row is
    # its sum
    ops.fill(sc.sums, 0.0)
    for g in range(KV):
        ops.dot(
            sc.simg[128 * g : 128 * g + 128].reshape(2, 1, HG, 8),
            sc.ones.reshape(1, 2, 8, 8),
            acc=sc.sums[64 * g : 64 * g + 64].reshape(1, 1, HG, 8),
            inline=True,
        )
        sc.s32[8 * g : 8 * g + 8] = sc.sums[64 * g : 64 * g + 64].reshape(HG, 8)[:, 0]
    sc.c32[0:16] = sc.ecf[:]
    sc.l[:] = sc.l[:] * sc.c32[:] + sc.s32[:]
    sc.simg[SN : SN + 32] = ops.bitcast(ops.bitcast(sc.ecf[:], i16), bf16)
    sc.simg[SN + 32 : SN + 64] = ops.bitcast(ops.bitcast(m[0:16], i16), bf16)
    sc.simg[SN + 64 : SN + 96] = ops.bitcast(ops.bitcast(sc.l[0:16], i16), bf16)
    # s in one copy: its reader takes it in one too
    with DA.handoff(tok):
        s[0:S_BLK] = sc.simg[0:S_BLK]


def kv_blk(s, v, y, blk, sc, tok=None):
    """y = c y + S V for block blk; the first block starts y from zero. tok
    is s's (full, empty) pair, held for the copy out of s."""
    blk = coerce_index(blk)
    with ops.switch(blk < 1):
        ops.fill(y, 0.0)
    # s in one copy, as its writer made it
    with DA.handoff(tok):
        sc.sl[0:S_BLK] = s[0:S_BLK]
    sc.corrf[:] = sc.c2.reshape(HEADS, 1).broadcast_to(HEADS, 8)
    vt = v.reshape(2, KV * DH // 8, 8, 8)
    for g in range(KV):
        corr = sc.corrf[64 * g : 64 * g + 64].reshape(1, 1, HG, 8)
        a = sc.sl[128 * g : 128 * g + 128].reshape(2, 1, HG, 8)
        for d in air.sequential(0, DH // 8, TILES, share_pointers=True):
            at = g * DH * HG + d * 64
            ops.dot(
                a,
                vt[:, g * DH // 8 + d : g * DH // 8 + d + TILES, :, :].transpose(
                    1, 0, 2, 3
                ),
                acc=y[at : at + 64 * TILES].reshape(TILES, 1, HG, 8),
                beta=corr.broadcast_to(TILES, 1, HG, 8),
                inline=True,
            )


def kv_fin(y, sink, o, sc):
    """o = bf16(bf16(y) * bf16(1 / (l + exp(sink - m)))) per head, l and m
    from the last block's s."""
    # exp(sink - m), its exponent clamped and taken to bf16
    sc.es[:] = ops.maximum(ops.minimum(_bf(_f(sink[0:16]) - sc.m2[0:16]), 88.0), -87.0)
    sc.lf[:] = sc.l2[:] + DA.exp_lut(sc.es[:])
    _inv(sc)
    sc.invb[:] = sc.inv.reshape(HEADS, 1).broadcast_to(HEADS, 8)
    for g in range(KV):
        for d in air.sequential(0, DH // 8):
            at = g * DH * HG + d * 64
            for ch in (0, 32):
                o[at + ch : at + ch + 32] = _bf(
                    _f(_bf(y[at + ch : at + ch + 32]))
                    * _f(sc.invb[64 * g + ch : 64 * g + ch + 32])
                )


def _inv(sc):
    """sc.inv = getInvBf16(sc.lf): x rounded half up to bf16, then 2^(253 -
    its exponent, + 1 on a zero mantissa) times the mantissa's reciprocal,
    looked up at 128 + the mantissa; every int and float built from bits."""
    sc.ib[:] = ops.bitcast(sc.lf[:], i32) + 0x8000
    sc.im[:] = _bf(ops.bitcast((((sc.ib[:] >> 16) & 0x7F) | 0x4300) << 16, f32))
    sc.ib[:] = (
        ops.select(ops.equal((sc.ib[:] >> 16) & 0x7F, 0), 254, 253)
        - ((sc.ib[:] >> 23) & 0xFF)
    ) << 23
    sc.inv[:] = _bf(ops.bitcast(sc.ib[:], f32)) * ops.lookup(sc.im[:], INV_VAL)
