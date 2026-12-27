# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS's MoE router, top-k and expert combine, as air.api ops
(FastFlowLM FLM_Xclbin/GPTOSS/gpt_npu_bin/kernel/gptoss_moe_router_{master,
slave}.cc and mvm_bf16.hpp).

A router block is 32 experts x 64 inputs, two tiles of 16 experts, each
column-major; the first block of the stream holds the bias. The experts are
ranked as FLM's bubble sort ranks them, largest logit first and equal logits
in expert order, and the softmax over the top TOP_K multiplies by the
square of the fast inverse square root of their sum. The cores round toward -inf."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i32

from ....fused_decode import act_lut

E, TOP_K, COLS, TILE, CHUNK = 32, 4, 64, 16, 128
FAR = 4096  # past any expert
INT_MIN = -(2**31)


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


def _exp(x):
    """getExpBf16: e^i times e^f for x's integer part i and fraction f in
    8.8 fixed point, each looked up, in f32."""
    return _f(ops.lookup(x, act_lut.EXP_INT, 8)) * _f(
        ops.lookup(x, act_lut.EXP_FRAC, 8)
    )


class Scratch:
    """The router cores' working buffers."""

    def __init__(self, scope, role):
        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=16)

        if role == "master":
            self.xs = buf(16, bf16)
        else:
            self.kb, self.lane = buf(E, i32), buf(16, i32)
            self.si, self.sk = buf(16, i32), buf(16, i32)
            self.top = buf(16, bf16)
            self.sf = buf(16, f32)
            self.bits = buf(16, i32)


def bias_init(w, acc):
    """acc = the router bias, the stream's first block."""
    acc[0:E] = _f(w[0:E])


@air.function(name="router_mvm")
def _mvm(w, x, acc, xs, j):
    for t in range(E // TILE):
        for c in air.sequential(0, COLS, 16):
            xs[:] = x[COLS * j + c : COLS * j + c + 16]
            a = acc[TILE * t : TILE * t + TILE]
            for k in range(16):
                o = TILE * COLS * t + TILE * (c + k)
                a = ops.fma(_f(w[o : o + TILE]), _f(xs[k : k + 1]), a)
            acc[TILE * t : TILE * t + TILE] = a


def mvm(w, x, acc, j, sc):
    """acc += block w . x[64 j :], a tile of 16 experts at a time."""
    _mvm(w, x, acc, sc.xs, j)


def flush(acc, logits):
    """logits = acc as bf16, in one write."""
    logits[0:E] = _bf(acc[0:E])


def _key(x):
    """An i32 that orders as the f32 x does, +0 and -0 alike."""
    k = ops.bitcast(x, i32)
    return ops.select(k < 0, INT_MIN - k, k)


@air.function(name="router_select")
def _select(logits, index, kb, lane, si, sk, top, base):
    for q in air.sequential(0, 16):
        lane[q : q + 1] = q
    for q in range(0, E, 16):
        kb[q : q + 16] = _key(_f(logits[q : q + 16]))
    for i in range(TOP_K):
        # the largest logit left, then its first expert
        sk[:] = ops.maximum(kb[0:16], kb[16:32])
        sk[0:1] = ops.reduce_max(sk[:])
        si[:] = ops.maximum(
            ops.select(ops.equal(kb[0:16], sk[0:1]), FAR - lane[:], 0),
            ops.select(ops.equal(kb[16:32], sk[0:1]), FAR - 16 - lane[:], 0),
        )
        si[0:1] = ops.reduce_max(si[:])
        j = FAR - coerce_index(si[0].as_index())
        index[i : i + 1] = j + base
        top[i : i + 1] = logits[j : j + 1]
        kb[j : j + 1] = INT_MIN


def select(logits, index, base, sc):
    """index[0:TOP_K] = the experts of the TOP_K largest logits, largest
    first, offset by base; their logits into sc.top."""
    _select(logits, index, sc.kb, sc.lane, sc.si, sc.sk, sc.top, base)


@air.function(name="router_softmax")
def _softmax(topw, top, sf, bits):
    # the softmax of the TOP_K: their offsets from the largest, clamped,
    # their exponents and those's sum
    top[:] = ops.maximum(ops.minimum(_bf(_f(top[:]) - _f(top[0:1])), 88.0), -87.0)
    top[:] = _bf(_exp(top[:]))
    sf[0:1] = _f(top[0:1])
    for i in range(1, TOP_K):
        sf[0:1] = sf[0:1] + _f(top[i : i + 1])
    # 1 / sum as the square of the fast inverse square root
    sf[1:2] = sf[0:1] * 0.5
    bits[0:1] = 0x5F3759DF - ops.bitcast(sf[0:1], i32) / 2
    sf[2:3] = ops.bitcast(bits[0:1], f32)
    for _ in range(2):
        sf[2:3] = sf[2:3] * (1.5 - sf[1:2] * sf[2:3] * sf[2:3])
    sf[2:3] = sf[2:3] * sf[2:3]
    for i in range(TOP_K):
        topw[i : i + 1] = _bf(_f(top[i : i + 1]) * sf[2:3])


def softmax(topw, sc):
    """topw[0:TOP_K] = the softmax of select's logits."""
    _softmax(topw, sc.top, sc.sf, sc.bits)


def combine(down, topw, out):
    """out = the TOP_K experts' down chunks weighted by topw: expert k's at
    down[128 k :]."""
    acc = 0.0
    for k in range(TOP_K):
        acc = ops.fma(_f(down[CHUNK * k : CHUNK * k + CHUNK]), _f(topw[k : k + 1]), acc)
    out[0:CHUNK] = _bf(acc)
