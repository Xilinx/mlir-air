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
from ..moe import glu

HD = 128  # a Gated DeltaNet value head
VC = 32  # a step core's chunk of a head
NC = HD // VC  # step cores


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


@air.function
def dn_norm_rhv(y, o, w, acc, st):
    """RMSNorm (eps 1e-6) times w of each 128-wide head of the step cores'
    outputs, o = [4 cores][NH heads][32 values], into head order y = [NH
    heads][128]; acc, st: f32 [16]."""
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
                y[h * HD + r * VC + i : h * HD + r * VC + i + 16] = _bf(wx * acc[0:1])


def _silu(x):
    """bf16 SiLU(x) of bf16 x: FastFlowLM's linear-approximation table."""
    return ops.linear_approx(x, act_lut.SILU)


@air.function
def gate_sigmoid(y, gate, o):
    """y = sigmoid(gate) o."""
    y[:] = _bf(_f(glu.sigmoid(gate[:])) * _f(o[:]))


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
