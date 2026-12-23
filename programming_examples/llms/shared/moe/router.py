# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Qwen MoE router's operations, transcribed from FastFlowLM's
FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding (router.cc, ab_proj.cc, sort.hpp,
nonLinearFunction.h): the router GEMV into float32 logits, a partial
selection of the TOP_K largest logits, then a softmax over those alone (the
renormalized top-k of a softmax over every expert).

A router block is 32 experts x 256 inputs of bf16, column-major; FLM splits
each block's rows between two cores, 16 apiece.
"""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i32

TOP_K = 8
BLOCK_ROWS = 32
BLOCK_COLS = 256
HALF = BLOCK_ROWS // 2


def _f(v):
    return ops.cast(v, f32)


def router_zero(logits, n=None):
    """logits[0:n] = 0, n the whole buffer by default."""
    logits[0 : n or logits.shape[0]] = 0.0


@air.function
def router_mvm(blk, x_full, logits, xs, rb, cb):
    """logits[32 rb ..] += block (rb, cb) . x_full[256 cb ..], both halves
    of the block's rows; xs: bf16 [16], the input columns of a step, whose
    lanes the products take."""
    for h in air.sequential(0, 2):
        at = BLOCK_ROWS * rb + HALF * h
        for c in air.sequential(0, BLOCK_COLS, 16):
            xs[:] = x_full[BLOCK_COLS * cb + c : BLOCK_COLS * cb + c + 16]
            acc = logits[at : at + HALF]
            for k in range(16):
                o = HALF * h + BLOCK_ROWS * (c + k)
                acc = ops.fma(_f(blk[o : o + HALF]), _f(xs[k : k + 1]), acc)
            logits[at : at + HALF] = acc


LOG2E = 1.44269504088896341
FAR = 4096  # past any expert
INT_MIN = -(2**31)


class TopkScratch:
    """router_topk's working buffers: the experts' order and the logits'
    keys (i32 [E]), and 16-lane vectors."""

    NAMES = ("idx", "kb", "si", "sk", "lane", "sf")

    def __init__(self, scope, n_experts):
        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=16)

        self.idx, self.kb = buf(n_experts, i32), buf(n_experts, i32)
        self.si, self.sk, self.lane = (buf(16, i32) for _ in range(3))
        self.sf = buf(16, f32)

    def buffers(self):
        return [getattr(self, n) for n in self.NAMES]


def _key(x):
    """An i32 that orders as the f32 x does, +0 and -0 alike: its bits, or
    INT_MIN minus them if negative."""
    k = ops.bitcast(x, i32)
    return ops.select(k < 0, INT_MIN - k, k)


@air.function(name="router_topk")
def _topk(logits, index, score, idx, kb, si, sk, lane, sf, base):
    n = logits.shape[0]
    for q in air.sequential(0, 16):
        lane[q : q + 1] = q
    for q in air.sequential(0, n, 16):
        idx[q : q + 16] = lane[:] + q
        kb[q : q + 16] = _key(logits[q : q + 16])
    for i in air.sequential(0, TOP_K):
        # the largest logit at or past i: the first vector's lanes before i
        # masked, then a max over the vectors and across one
        sk[:] = ops.select(lane[:] < i, INT_MIN, kb[0:16])
        for q in air.sequential(16, n, 16):
            sk[:] = ops.maximum(sk[:], kb[q : q + 16])
        sk[0:1] = ops.reduce_max(sk[:])
        # its first position past i: the largest FAR - position over the
        # lanes that hold it
        hit = ops.select(ops.equal(kb[0:16], sk[0:1]), FAR - lane[:], 0)
        si[:] = ops.select(lane[:] < i, 0, hit)
        for q in air.sequential(16, n, 16):
            hit = ops.select(ops.equal(kb[q : q + 16], sk[0:1]), FAR - (lane[:] + q), 0)
            si[:] = ops.maximum(si[:], hit)
        si[0:1] = ops.reduce_max(si[:])
        j = FAR - coerce_index(si[0].as_index())
        for b in (idx, kb):
            si[1:2] = b[i : i + 1]
            b[i : i + 1] = b[j : j + 1]
            b[j : j + 1] = si[1:2]
        sf[0:1] = logits[i : i + 1]
        logits[i : i + 1] = logits[j : j + 1]
        logits[j : j + 1] = sf[0:1]
    # 2^-127 flushes to zero, so the lanes past TOP_K drop out of the sum
    sf[:] = -127.0
    for i in air.sequential(0, TOP_K):
        sf[i : i + 1] = (logits[i : i + 1] - logits[0:1]) * LOG2E
    sf[:] = ops.cast(ops.cast(ops.exp2(sf[:]), bf16), f32)
    # the lanes past TOP_K are 0 now: the sum, then its inverse, there
    sf[TOP_K : TOP_K + 1] = sf[0:1]
    for i in air.sequential(1, TOP_K):
        sf[TOP_K : TOP_K + 1] = sf[TOP_K : TOP_K + 1] + sf[i : i + 1]
    # 1 / sum, divided as the kernel does: the first exponent is 2^0 = 1 (a
    # constant 1.0 over x is taken for the approximate inverse)
    sf[TOP_K : TOP_K + 1] = sf[0:1] / sf[TOP_K : TOP_K + 1]
    for i in air.sequential(0, TOP_K):
        index[i : i + 1] = idx[i : i + 1] + base
        score[i : i + 1] = sf[i : i + 1] * sf[TOP_K : TOP_K + 1]


# for a core short of program memory
_topk_small = air.function(name="router_topk_small", minsize=True)(_topk.body)


def router_topk(logits, index, score, scratch, base, minsize=False):
    """index[0:TOP_K] = the experts of the TOP_K largest logits, largest first,
    offset by base; score[0:TOP_K] = their softmax. FastFlowLM's selection: a
    swap can move a lower expert behind an equal logit. logits is reordered in
    place; scratch: a TopkScratch. minsize: the body built for size."""
    fn = _topk_small if minsize else _topk
    fn(logits, index, score, *scratch.buffers(), base)


def router_topk_at(logits, index, score, scratch, a, b, minsize=False):
    """router_topk of layer b of the run: its experts' rows start at
    a + E b."""
    router_topk(logits, index, score, scratch, a + logits.shape[0] * b, minsize)


@air.function(minsize=True)
def router_logits_round(u, logits):
    """logits[k] = u[2 k] + u[2 k + 1]: the logits as a GEMV array round of
    bf16 hi / lo pairs (Qwen4's gemv.bf16_step16)."""
    for k in air.sequential(0, logits.shape[0]):
        logits[k : k + 1] = _f(u[2 * k : 2 * k + 1]) + _f(u[2 * k + 1 : 2 * k + 2])


@air.function
def router_slot(index, slot, a, b):
    """index[slot] = a + b: a row the core starts a transfer of."""
    index[slot : slot + 1] = a + b
