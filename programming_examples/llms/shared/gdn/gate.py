# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Gated DeltaNet mixer output's gate, transcribed from FastFlowLM's
FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/kernels (gate.cc, delta_net_norm.cc):
a Gated DeltaNet layer's per-head RMSNorm of o times SiLU(z), a full-attention
layer's o times sigmoid(gate)."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32

from ....fused_decode import act_lut
from ..decode import sigmoid as native
from ..moe import glu

HD = 128  # a Gated DeltaNet value head
VC = 32  # a step core's chunk of a head
NC = HD // VC  # step cores


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


def _dn(y, o, w, acc, st, product):
    """dn_norm_rhv's body, its last product product(wx, inv)."""
    nh = o.shape[0] // HD
    for h in air.sequential(0, nh):
        acc[:] = 0.0
        for r in range(NC):
            for i in range(0, VC, 16):
                at = r * nh * VC + h * VC + i
                xv = _f(o[at : at + 16])
                acc[:] = ops.fma(xv, xv, acc[:])
        st[0:1] = ops.reduce_add(acc[:])
        st[0:1] = st[0:1] * (1.0 / HD) + 1e-6
        acc[:] = ops.rsqrt(_f(st[0:1]))
        for r in range(NC):
            for i in range(0, VC, 16):
                at = r * nh * VC + h * VC + i
                wx = _f(o[at : at + 16]) * _f(w[r * VC + i : r * VC + i + 16])
                y[h * HD + r * VC + i : h * HD + r * VC + i + 16] = _bf(
                    product(wx, acc[0:1])
                )


@air.function
def dn_norm_rhv(y, o, w, acc, st):
    """RMSNorm (eps 1e-6) times w of each 128-wide head of the step cores'
    outputs, o = [4 cores][NH heads][32 values], into head order y = [NH
    heads][128]; acc, st: f32 [16]."""
    _dn(y, o, w, acc, st, lambda wx, inv: wx * inv)


def _mac16(a, b, lb):
    """a b from two bf16 limbs of each, ah bh + ah bl + al bh (f32_math.h
    mac16); lb: bf16 [16] scratch ah, al, bh, bl."""
    ah, al, bh, bl = lb
    ah[:] = _bf(a)
    al[:] = _bf(a - _f(ah[:]))
    bh[:] = _bf(b)
    bl[:] = _bf(b - _f(bh[:]))
    return ops.fma(
        _f(al[:]),
        _f(bh[:]),
        ops.fma(_f(ah[:]), _f(bl[:]), ops.fma(_f(ah[:]), _f(bh[:]), 0.0)),
    )


def _dn_f32(y, o, w, acc, st, *lb):
    _dn(y, o, w, acc, st, lambda wx, inv: _mac16(wx, inv, lb))


# dn_norm_rhv with its last product in float32 (f32_math.h fmul16), as Qwen4's
# kernel ran it: in the core's mode the first time a dispatch calls it, in
# round to nearest even after that, which its sigmoid gate set and left set.
# lb: bf16 [16] x 4.
dn_norm_rhv_f32 = air.function(name="dn_norm_rhv_f32")(_dn_f32)
dn_norm_rhv_f32_even = air.function(
    name="dn_norm_rhv_f32_even", rounding_mode="to_nearest_even"
)(_dn_f32)


def _silu(x):
    """bf16 SiLU(x) of bf16 x: FastFlowLM's linear-approximation table."""
    return ops.linear_approx(x, act_lut.SILU)


@air.function
def gate_sigmoid(y, gate, o):
    """y = sigmoid(gate) o."""
    y[:] = _bf(_f(glu.sigmoid(gate[:])) * _f(o[:]))


@air.function(rounding_mode="to_nearest_even")
def gate_sigmoid_f32(y, gate, o, *ss):
    """y = sigmoid(gate) o with the native float32 sigmoid, which needs
    round to nearest even (f32_math.h sigmoid_native, as Qwen4 runs it);
    ss: a decode.sigmoid.Scratch's buffers."""
    sc = native.Scratch.of(ss)
    for i in air.sequential(0, y.shape[0], 32):
        sc.v[:] = _f(gate[i : i + 32])
        native.native(sc)
        y[i : i + 32] = _bf(_f(_bf(sc.out[:])) * _f(o[i : i + 32]))


@air.function
def gate_silu(y, z, o):
    """y = SiLU(z) o."""
    y[:] = _bf(_f(_silu(z[:])) * _f(o[:]))


@air.function
def z_round(z, rnd, j):
    """z[512 j ..] = round j of the z projection."""
    n = rnd.shape[0]
    z[n * j : n * j + n] = rnd[:]


@air.function
def z_round2(z, rnd, j):
    """Two tokens' round j: rnd is [column][core][token][32 rows], column c
    the 128-row group 4 j + c; z is [2][n], token 1 after token 0."""
    n = z.shape[0] // 2
    for t in air.sequential(0, 2):
        for c in air.sequential(0, 4):
            for r in air.sequential(0, 4):
                src = ((c * 4 + r) * 2 + t) * VC
                dst = t * n + 512 * j + 128 * c + VC * r
                z[dst : dst + VC] = rnd[src : src + VC]


@air.function
def gate_silu_tz(z, o, t):
    """z[t] = SiLU(z[t]) o, in place in token t of z [2][n]; o one token's."""
    n = o.shape[0]
    z[t * n : t * n + n] = _bf(_f(_silu(z[t * n : t * n + n])) * _f(o[:]))


@air.function
def gate_sigmoid_tz(z, o, t):
    """z[t] = sigmoid(z[t]) o, in place in token t of z [2][n]; o one
    token's."""
    n = o.shape[0]
    z[t * n : t * n + n] = _bf(_f(glu.sigmoid(z[t * n : t * n + n])) * _f(o[:]))
