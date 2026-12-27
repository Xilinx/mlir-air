# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The MoE GLU core's operations, after FastFlowLM's
FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/kernels/glu.cc. The core takes the
GEMV array's rounds of 512 rows (4 columns x 128) and

  - activates the shared expert's gate/up rounds ([up, gate, up, gate] 128
    rows each) into its down rows (glu_shared_round),
  - activates the routed experts' rounds: a round is one 128-row slice of up
    (or gate) of the 4 experts of a turn, column e the expert of rank e
    (glu_expert_round),
  - adds score x down rows of each turn's experts into a float32 sum
    (moe_acc_round),

then the RMS core gates the shared expert (shared_gate_dot, _apply) and the
GLU core adds the routed sum (moe_out). GPT-OSS's GLU is swiglu_slice.

SiLU(g) = g sigmoid(g). The sigmoid is 0.5 (tanh(g / 2) + 1), each step
rounded to bf16 as the herd's rounding mode rounds; given a
shared.decode.sigmoid scratch, it is FastFlowLM's native sigmoid instead.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32

from ..decode import sigmoid as native
from ....fused_decode import act_lut

SL = 128  # a column's rows of a round
NC = 4  # columns
NL = 32  # the native sigmoid's lanes
TB = 32  # a core's rows of a block, in a two-token round


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


def sigmoid(x):
    """bf16 sigmoid of bf16 x: 0.5 (tanh(x / 2) + 1)."""
    t = _bf(ops.tanh(_f(x) * 0.5))
    return _bf(_f(_bf(_f(t) + 1.0)) * 0.5)


@air.function(name="sigmoid_native")
def _native(*bufs):
    # out of line wherever a core calls it twice: inlined, its constants
    # are hoisted to the core's entry and spilled
    native.native(native.Scratch.of(bufs))


def _act(g, ss):
    """bf16(SiLU(g)) of bf16 g; NL lanes with a native scratch ss."""
    if ss is None:
        return _bf(_f(g) * _f(sigmoid(g)))
    ss.v[:] = _f(g)
    _native(*ss.buffers())
    return _bf(_f(g) * _f(_bf(ss.out[:])))


def _glu(y, yi, g, gi, u, ui, n, ss):
    """y[yi ..] = bf16(bf16(SiLU(g[gi ..])) u[ui ..]) over n rows."""
    if ss is None:
        act = _act(g[gi : gi + n], None)
        y[yi : yi + n] = _bf(_f(act) * _f(u[ui : ui + n]))
        return
    for c in air.sequential(0, n, NL):
        act = _act(g[gi + c : gi + c + NL], ss)
        y[yi + c : yi + c + NL] = _bf(_f(act) * _f(u[ui + c : ui + c + NL]))


def _split(rest):
    """(the native scratch or None, the indices) of a function's trailing
    arguments."""
    n = len(native.Scratch.NAMES)
    if len(rest) > n:
        return native.Scratch.of(rest[:n]), rest[n:]
    return None, rest


def _bufs(ss):
    return ss.buffers() if ss else ()


@air.function(name="glu_shared_round")
def _shared_round(hs, rnd, *rest):
    ss, (j,) = _split(rest)
    for t in range(2):
        _glu(hs, 2 * SL * j + SL * t, rnd, 2 * SL * t + SL, rnd, 2 * SL * t, SL, ss)


def glu_shared_round(hs, rnd, j, ss=None):
    """Shared gate/up round j = [up 2j, gate 2j, up 2j+1, gate 2j+1]:
    hs[256 j ..] = SiLU(gate) up for both slices."""
    _shared_round(hs, rnd, *_bufs(ss), j)


@air.function(name="glu_expert_round")
def _expert_round(h, u, g, *rest):
    ss, (s,) = _split(rest)
    i = h.shape[0] // NC
    for e in air.sequential(0, NC):
        _glu(h, e * i + SL * s, g, e * SL, u, e * SL, SL, ss)


def glu_expert_round(h, u, g, s, ss=None):
    """Experts' slice s: h[e][128 s ..] = SiLU(g[e]) u[e], e the column."""
    _expert_round(h, u, g, *_bufs(ss), s)


@air.function(name="glu_expert_round_sc")
def _expert_round_sc(h, u, g, score, *rest):
    ss, (s, t) = _split(rest)
    i = h.shape[0] // NC
    for e in air.sequential(0, NC):
        k = NC * t + e
        at = e * i + SL * s
        for c in air.sequential(0, SL, NL):
            gi = e * SL + c
            hu = _f(_act(g[gi : gi + NL], ss)) * _f(u[gi : gi + NL])
            h[at + c : at + c + NL] = _bf(hu * score[k : k + 1])


def glu_expert_round_sc(h, u, g, s, score, t, ss):
    """glu_expert_round with each expert's routing weight applied before its
    down projection (down is linear): h[e][128 s ..] = bf16(SiLU(g[e]) u[e]
    score[4 t + e]), the product in f32, one rounding. Native sigmoid."""
    _expert_round_sc(h, u, g, score, *ss.buffers(), s, t)


@air.function
def glu_silu(y, gate, up):
    """y = SiLU(gate) up."""
    _glu(y, 0, gate, 0, up, 0, y.shape[0], None)


def _score_acc(acc, ai, x, xi, n, score, k):
    """acc[ai ..] += score[k] x[xi ..] over n rows; x is bf16-exact, so the
    score meets it as two bf16 limbs on the bf16 multiply-accumulate, low
    first."""
    sc = score[k : k + 1]
    hi = _bf(sc)
    lo = _bf(sc - _f(hi))
    xv = _f(x[xi : xi + n])
    a = acc[ai : ai + n]
    acc[ai : ai + n] = ops.fma(xv, _f(hi), ops.fma(xv, _f(lo), a))


@air.function
def moe_acc_round(acc, rnd, score, t, rg):
    """Down row group rg of the experts of turn t:
    acc[128 rg ..] += score[4 t + e] rnd[128 e ..]."""
    for e in air.sequential(0, NC):
        _score_acc(acc, SL * rg, rnd, e * SL, SL, score, NC * t + e)


@air.function
def score_acc(acc, x, score, k):
    """acc += score[k] x."""
    _score_acc(acc, 0, x, 0, acc.shape[0], score, k)


@air.function
def acc_zero(acc):
    acc[:] = 0.0


@air.function(name="shared_gate_dot")
def _gate_dot(h, w, g, part):
    part[:] = 0.0
    for i in air.sequential(0, h.shape[0], 16):
        part[:] = ops.fma(_f(h[i : i + 16]), _f(w[i : i + 16]), part[:])
    part[0:1] = ops.reduce_add(part[:])
    g[0:1] = _bf(part[0:1])


def shared_gate_dot(h, w, g, part):
    """g[0] = bf16(h . w): the products summed in 16 lanes, then across
    them; part is float32 [16]."""
    _gate_dot(h, w, g, part)


@air.function(name="shared_gate_apply")
def _gate_apply(g, s, *bufs):
    if not bufs:
        s[:] = _bf(_f(s[:]) * _f(sigmoid(g[0:1])))
        return
    ss = native.Scratch.of(bufs)
    ss.v[:] = _f(g[0:1])
    _native(*bufs)
    ss.x[:] = _bf(ss.out[:])
    s[:] = _bf(_f(s[:]) * _f(ss.x[0:1]))


def shared_gate_apply(g, s, ss=None):
    """s *= bf16(sigmoid(g[0]))."""
    _gate_apply(g, s, *_bufs(ss))


def shared_gate(h, w, s, g, part):
    """s *= sigmoid(bf16(h . w)): shared_gate_dot into g, then
    shared_gate_apply."""
    _gate_dot(h, w, g, part)
    _gate_apply(g, s)


@air.function
def moe_out(y, s, acc):
    """y = s + bf16(acc): the gated shared expert plus the routed sum."""
    y[:] = _bf(_f(s[:]) + _f(_bf(acc[:])))


@air.function
def moe_out_routed(y, acc):
    """y = bf16(acc): a model with no shared expert."""
    y[:] = _bf(acc[:])


@air.function
def glu2_round(h, rnd, j):
    """Two tokens' gate/up round j (the speculative decode's verify pass): a
    round is [column][core][token][32 rows], column c holding the 128-row
    group 4 j + c. h[t][256 j ..] = SiLU(gate) up of both slices [up 2j,
    gate 2j, up 2j+1, gate 2j+1], for tokens t = 0, 1; h is [2][half]."""
    half = h.shape[0] // 2
    for t in air.sequential(0, 2):
        for s in air.sequential(0, 2):
            for r in air.sequential(0, NC):
                u = ((2 * s * NC + r) * 2 + t) * TB
                g = (((2 * s + 1) * NC + r) * 2 + t) * TB
                _glu(
                    h, t * half + 2 * SL * j + SL * s + TB * r, rnd, g, rnd, u, TB, None
                )


MLP_LIMIT = 7.0  # GPT-OSS's clamp of gate and up


@air.function(name="swiglu_slice")
def swiglu_slice(x, y):
    """GPT-OSS's clamped SwiGLU of a slice x = [gate | up] into y: s = SiLU(
    min(gate, 7)) by getCustomSILU's table, y = s + s clamp(up, -7, 7)."""
    n = y.shape[0]
    for i in air.sequential(0, n, 16):
        g = ops.minimum(x[i : i + 16], MLP_LIMIT)
        u = ops.maximum(ops.minimum(x[n + i : n + i + 16], MLP_LIMIT), -MLP_LIMIT)
        sv = _f(ops.linear_approx(g, act_lut.CUSTOM_SILU))
        y[i : i + 16] = _bf(ops.fma(_f(u), sv, sv))
