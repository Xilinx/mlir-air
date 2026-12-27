# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B's MoE router top-k (transformers' HYV3TopKRouter), as
air.api ops: on the float32 router logits z of the N_EXPERTS experts,

  s = sigmoid(z), the TOP_K experts of the largest s + bias (bias float32,
  per expert, picks the experts only), weights s / (sum s + 1e-20) * 2.826
  over those TOP_K.

The logits buffer holds [z (N_EXPERTS) | bias (N_EXPERTS) | flag (16)]: bias
puts the bias and the flag there from the layer's bias block. A nonzero flag
marks a dense layer, whose FFN runs as TOP_K expert-shaped chunks in the first
TOP_K expert slots, each with weight 1.

The sigmoid is f32_math.h's, in float32: exp by range reduction and a
polynomial, the reciprocal by Newton steps. The core rounds toward -inf, as
the kernel ran, and needs STACK_SIZE of stack."""

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api.types import bf16, f32, i32

import hy_memory_30b_a3b_q4nx_weights as W

E, TOP_K, SCALE = W.N_EXPERTS, W.TOP_K, W.ROUTER_SCALE
STACK_SIZE = 4096
FAR = 4096  # past any expert
INT_MIN = -(2**31)
EXP_C = (
    1.0,
    0.69314718055994531,
    0.24022650695910071,
    0.05550410866482158,
    0.00961812910762848,
    0.00133335581464284,
    0.00015403530393381,
    0.00001525273380405,
    0.00000132154867901,
    0.00000010178086009,
)


def _bf(x):
    return ops.cast(x, bf16)


class Scratch:
    """The router core's working buffers."""

    NAMES = ("kb", "lane", "sf", "t", "e", "ni", "ec", "si", "sk", "w", "pick")

    def __init__(self, scope):
        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=16)

        self.kb = buf(E, i32)  # the selection scores as ordered keys
        self.lane = buf(16, i32)
        self.sf, self.t, self.e = buf(16, f32), buf(16, f32), buf(16, f32)
        self.ni = buf(16, i32)
        self.ec = buf(16, f32)  # the polynomial's coefficients
        self.si, self.sk = buf(16, i32), buf(16, i32)
        self.w = buf(16, f32)  # the sum, the scale, the factor
        self.pick = buf(16, i32)

    def buffers(self):
        return [getattr(self, n) for n in self.NAMES]


def bias(raw, lg):
    """lg[E ..] = the bias block's float32 bias and flag: the layer's first
    router-weight transfer, [bias (E) | flag | 0 ...] as float32 in bf16
    slots; raw is the block's buffer, i8."""
    lg[E : 2 * E + 16] = raw.view_as(f32, [E + 16], vector=16)[:]


def _key(x):
    """An i32 that orders as the f32 x does, +0 and -0 alike."""
    k = ops.bitcast(x, i32)
    return ops.select(k < 0, INT_MIN - k, k)


def _exp(sc):
    """sc.sf = exp_f32(sc.sf)."""
    # x clamped (min / max as aie's: the sign of the difference in
    # bf16), x log2(e) = n + f
    sc.t[:] = ops.select(_bf(sc.sf[:] - 87.0) >= 0.0, 87.0, sc.sf[:])
    sc.t[:] = ops.select(_bf(sc.t[:] + 87.0) < 0.0, -87.0, sc.t[:])
    sc.t[:] = sc.t[:] * 1.44269504088896341
    # n = t to nearest even, as aie::to_fixed takes it whatever the core's
    # mode: by adding and taking away 1.5 2^23 (|t| < 2^22)
    sc.e[:] = (sc.t[:] + 12582912.0) - 12582912.0
    sc.ni[:] = ops.cast(sc.e[:], i32)
    sc.t[:] = sc.t[:] - sc.e[:]
    sc.e[:] = EXP_C[9]
    for k in air.sequential(0, 9):
        sc.e[:] = sc.e[:] * sc.t[:] + sc.ec[8 - k : 9 - k]
    sc.sf[:] = ops.bitcast(ops.bitcast(sc.e[:], i32) + (sc.ni[:] << 23), f32)


def _recip(sc):
    """sc.sf = recip_f32(sc.sf): the bit-pattern guess, three Newton steps."""
    sc.e[:] = ops.bitcast(0x7EF311C3 - ops.bitcast(sc.sf[:], i32), f32)
    for _ in air.sequential(0, 3):
        sc.e[:] = sc.e[:] * (2.0 - sc.sf[:] * sc.e[:])
    sc.sf[:] = sc.e[:]


def _sigmoid(sc):
    """sc.sf = 1 / (1 + exp(-sc.sf)), f32_math.h's sigmoid_f32."""
    # -z as the kernel takes it, a float32 product by -1: rounded toward -inf,
    # its limbs do not always sum back to z
    sc.sf[:] = sc.sf[:] * -1.0
    _exp(sc)
    sc.sf[:] = sc.sf[:] + 1.0
    _recip(sc)


@air.function(name="router_topk_sig")
def _topk(lg, index, score, *rest):
    *bufs, base = rest
    sc = type("S", (), dict(zip(Scratch.NAMES, bufs)))
    for q in air.sequential(0, 16):
        sc.lane[q : q + 1] = q
    for k in range(10):
        sc.ec[k : k + 1] = EXP_C[k]
    sc.w[0:1] = SCALE
    sc.si[0:1] = ops.bitcast(lg[2 * E : 2 * E + 1], i32) & 0x7FFFFFFF
    with ops.switch(coerce_index(sc.si[0].as_index()) > 0) as dense:
        # a dense layer's chunks
        for i in range(TOP_K):
            index[i : i + 1] = base + i
            score[i : i + 1] = 1.0
    with dense.otherwise():
        # s = sigmoid(z) in place, the selection s + bias as keys
        for i in air.sequential(0, E, 16):
            sc.sf[:] = lg[i : i + 16]
            _sigmoid(sc)
            lg[i : i + 16] = sc.sf[:]
            sc.kb[i : i + 16] = _key(sc.sf[:] + lg[E + i : E + i + 16])
        # TOP_K passes, each removing its pick; on a tie the lower expert
        sc.w[1:2] = 0.0
        for i in air.sequential(0, TOP_K):
            sc.sk[:] = sc.kb[0:16]
            for q in air.sequential(16, E, 16):
                sc.sk[:] = ops.maximum(sc.sk[:], sc.kb[q : q + 16])
            sc.sk[0:1] = ops.reduce_max(sc.sk[:])
            sc.si[:] = 0
            for q in air.sequential(0, E, 16):
                hit = ops.select(
                    ops.equal(sc.kb[q : q + 16], sc.sk[0:1]), FAR - (sc.lane[:] + q), 0
                )
                sc.si[:] = ops.maximum(sc.si[:], hit)
            sc.si[0:1] = ops.reduce_max(sc.si[:])
            j = FAR - coerce_index(sc.si[0].as_index())
            sc.pick[i : i + 1] = j
            sc.kb[j : j + 1] = INT_MIN
            sc.w[1:2] = sc.w[1:2] + lg[j : j + 1]
        sc.w[2:3] = sc.w[0:1] / (sc.w[1:2] + 1e-20)
        for i in range(TOP_K):
            j = coerce_index(sc.pick[i].as_index())
            index[i : i + 1] = base + j
            score[i : i + 1] = lg[j : j + 1] * sc.w[2:3]


def topk(lg, index, score, sc, a, b):
    """index[0:TOP_K] = the experts picked, largest s + bias first, offset by
    a + E b (this layer's first expert row); score[0:TOP_K] = their weights.
    lg as bias left it, with the logits in front; overwritten."""
    _topk(lg, index, score, *sc.buffers(), coerce_index(a) + E * coerce_index(b))


def picker(scope):
    """topk on scratch allocated in scope: pick(lg, index, score, a, b)."""
    sc = Scratch(scope)
    return lambda lg, index, score, a, b: topk(lg, index, score, sc, a, b)
