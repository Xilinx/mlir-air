# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The decode attention of the natural-layout models (olmo2, phi-2): a core's
independent MHA heads of dimension 128, K and V as [key][head][dim], 16 keys a
block. qk_blk writes a block's exponents and its corrections, kv_blk takes
them into y and the denominators, kv_fin divides. Rounding is the herd's:
the kernels never set one."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8, i16, i32

from decode_attn_ops import exp_lut, handoff

KEYS = 16
# keys whose scores are formed at once, each in its own accumulator
UNROLL = 4
DH = 128
LOWEST = -3.3895313892515355e38  # bf16's lowest finite


class Scratch:
    """A qk (role "qk") or kv ("kv") core's temporaries for `heads` heads at
    score scale `scale`; bias, the lane of o set to 1 for the O projection's
    bias, or None."""

    def __init__(self, scope, heads, scale, role, bias=None):
        self.heads, self.scale, self.bias = heads, scale, bias
        # s's size: the exponents, then the corrections' f32 bits
        self.ssz = (KEYS * heads + 16 + 63) // 64 * 64

        def buf(n, dtype, vector):
            return air.alloc([n], dtype, scope=scope, vector=vector)

        self.vi = buf(16, i32, 16)
        self.sum = buf(16, f32, 16)
        if role == "qk":
            self.acc = buf(32 * UNROLL, f32, 32)
            self.lg = buf(KEYS, bf16, 16)
            self.e = buf(KEYS, bf16, 16)
            self.mx = buf(16, bf16, 16)
            self.cf = buf(16, f32, 16)
            self.c = buf(16, f32, 16)
            self.pos = buf(KEYS, bf16, 16)
            self.rem = buf(KEYS, bf16, 16)
            # s as written
            self.sw = buf(self.ssz, bf16, 32)
        else:
            self.acc = buf(32, f32, 32)
            self.one = buf(16, f32, 16)
            # s as read, and its corrections as f32
            raw = buf(2 * self.ssz, i8, None)
            self.sr = raw.view_as(bf16, [self.ssz], vector=32)
            self.c = raw.view_as(f32, [16], at=2 * KEYS * heads, vector=16)


def _f(x):
    return ops.cast(x, f32)


def _bf(x):
    return ops.cast(x, bf16)


def _rem(sc, blk, length):
    """sc.vi = the keys of block blk below length, at most 16."""
    sc.vi[:] = KEYS
    with ops.switch(length - blk * KEYS < KEYS):
        sc.vi[:] = length - blk * KEYS


def _clamp(x):
    return ops.minimum(ops.maximum(x, -87.0), 88.0)


def qk_blk(q, k, m, s, blk, length, sc, tok=None):
    """Block blk's exponents exp(q k * scale - max) of each head, 0 past
    length, into s[head][16]; the running max m; the corrections
    exp(old max - new max) behind (0 at the first block). s, shared with
    the kv core, is written in one copy, holding tok = (empty, full)."""
    stride = sc.heads * DH
    c, sw = sc.c, sc.sw
    with ops.switch(length - blk * KEYS > 0):
        _rem(sc, blk, length)
        sc.rem[:] = ops.cast(sc.vi[:], bf16)
        for t in range(KEYS):
            sc.pos[t : t + 1] = float(t + 1)
        valid = sc.pos[:] <= sc.rem[:]
        for h in air.sequential(0, sc.heads):
            for t2 in air.sequential(0, KEYS, UNROLL):
                for u in range(UNROLL):
                    t = t2 + u
                    acc = sc.acc[32 * u : 32 * u + 32]
                    acc[...] = 0.0
                    for d in range(0, DH, 32):
                        at = t * stride + h * DH + d
                        acc[...] = ops.fma(
                            _f(q[h * DH + d : h * DH + d + 32]),
                            _f(k[at : at + 32]),
                            acc,
                        )
                for u in range(UNROLL):
                    t = t2 + u
                    sc.sum[t : t + 1] = ops.reduce_add(sc.acc[32 * u : 32 * u + 32])
            # all 16 at once: lane by lane, the kernels' scalar product
            sc.lg[:] = _bf(sc.sum[:] * sc.scale)
            sc.mx[0:1] = ops.reduce_max(ops.select(valid, sc.lg[:], LOWEST))
            with ops.switch(blk > 0):
                sc.mx[0:1] = ops.maximum(sc.mx[0:1], m[h : h + 1])
            sc.e[:] = _clamp(_bf(_f(sc.lg[:]) - _f(sc.mx[0:1])))
            sc.e[:] = _bf(exp_lut(sc.e[:]))
            sw[h * KEYS : h * KEYS + KEYS] = ops.select(valid, sc.e[:], 0.0)
            c[h : h + 1] = 0.0
            with ops.switch(blk > 0):
                sc.e[0:1] = _bf(_f(m[h : h + 1]) - _f(sc.mx[0:1]))
                sc.e[:] = _clamp(sc.e[0:1])
                sc.cf[:] = exp_lut(sc.e[:])
                c[h : h + 1] = sc.cf[0:1]
            m[h : h + 1] = sc.mx[0:1]
        at = KEYS * sc.heads
        sw[at : at + 32] = ops.bitcast(ops.bitcast(c[:], i16), bf16)
        with handoff(tok):
            s[0 : sc.ssz] = sw[0 : sc.ssz]


def kv_blk(s, v, y, l, blk, length, sc, tok=None):
    """y = c y + the exponents times V, l = l c + their sums, per head; both
    zeroed at the first block. s is read in one copy, holding tok =
    (full, empty)."""
    stride = sc.heads * DH
    c, sr = sc.c, sc.sr
    with ops.switch(blk < 1):
        ops.fill(y, 0.0)
        l[0:16] = 0.0
    with ops.switch(length - blk * KEYS > 0):
        _rem(sc, blk, length)
        n = sc.vi[0].as_index()
        with handoff(tok):
            sr[0 : sc.ssz] = s[0 : sc.ssz]
        for h in air.sequential(0, sc.heads):
            sc.sum[0:1] = ops.reduce_add(_f(sr[h * KEYS : h * KEYS + KEYS]))
            l[h : h + 1] = l[h : h + 1] * c[h : h + 1] + sc.sum[0:1]
            for d in air.sequential(0, DH, 32):
                at = h * DH + d
                sc.acc[:] = y[at : at + 32] * c[h : h + 1]
                for t in air.sequential(0, n):
                    sc.acc[:] = ops.fma(
                        _f(v[t * stride + at : t * stride + at + 32]),
                        _f(sr[h * KEYS + t : h * KEYS + t + 1]),
                        sc.acc[:],
                    )
                y[at : at + 32] = sc.acc[:]


def kv_fin(y, l, o, sc):
    """o = y / l per head, in bf16."""
    # a constant 1.0 over l would become the approximate inverse
    sc.one[:] = 1.0
    for h in air.sequential(0, sc.heads):
        sc.sum[0:1] = sc.one[0:1] / l[h : h + 1]
        for d in air.sequential(0, DH, 32):
            at = h * DH + d
            o[at : at + 32] = _bf(y[at : at + 32] * sc.sum[0:1])
    if sc.bias is not None:
        o[sc.bias : sc.bias + 1] = 1.0
