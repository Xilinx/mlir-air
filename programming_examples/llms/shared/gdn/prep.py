# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The inputs of a Gated DeltaNet decode step, transcribed from FastFlowLM's
FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/kernels (conv.cc, ab_proj.cc,
nonLinearFunction.h), with their approximations: SiLU through the exp2
instruction and the vector inverse, q and k l2-normalized through the
inverse square root, softplus through FLM's linear-approximation table,
sigmoid through tanh."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8

from ....fused_decode import act_lut
from ..decode import f32_math as F

HD = 128  # head dim, keys and values
V = 16
VC = 32  # a core's rows of a round
LOG2_E = 1.4453125  # bf16(log2 e)
SCALE = 0.08837890625  # bf16(1 / sqrt(128))


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


def _conv(xs, hx, y, at, sf, i, fs=None):
    """y[at + i ..] = SiLU(x0 w0 + x1 w1 + x2 w2 + x3 w3), 16 channels: xs
    the four inputs' slices, the weights hx[3 HD + i ..] on. With fs, an
    f32_math.Scratch, SiLU(y) = sigmoid_f32(y) y in float32."""
    acc = _f(xs[0]) * _f(hx[3 * HD + i : 3 * HD + i + V])
    for t, x in enumerate(xs[1:]):
        acc = ops.fma(_f(x), _f(hx[(4 + t) * HD + i : (4 + t) * HD + i + V]), acc)
    sf[:] = acc
    if fs is not None:
        fs.sf[:] = sf[:]
        F.sigmoid_f32(*fs.buffers())
        y[at + i : at + i + V] = _bf(fs.sf[:] * sf[:])
        return
    # SiLU(y) = y / (1 + 2^(-y log2 e))
    ys = _f(_bf(sf[:])) * -LOG2_E
    den = _f(_bf(ops.exp2(ys))) + 1.0
    y[at + i : at + i + V] = _bf((1.0 / den) * sf[:])


@air.function
def gdn_conv_cache(hx, rnd, y, ho, sf, c):
    """The causal depthwise conv4 of chunk c's 128 channels, then SiLU:
    hx = [x0, x1, x2, w0, w1, w2, w3] from the cache, x3 the chunk's new input
    (chunk c % 4 of a 512-row round), y[128 c ..] the output; the cache's next
    inputs ho = [x1, x2, x3]. sf: f32 [16]."""
    _conv_cache(hx, rnd, y, ho, sf, c, None)


@air.function
def gdn_conv_cache_f32(hx, rnd, y, ho, sf, c, *fs):
    """gdn_conv_cache with SiLU in float32 (sigmoid_f32), as Qwen4 runs
    it; fs: an f32_math.Scratch's buffers."""
    _conv_cache(hx, rnd, y, ho, sf, c, F.Scratch.of(fs))


def _conv_cache(hx, rnd, y, ho, sf, c, fs):
    x3 = HD * (c % 4)
    # two steps a trip: the loop's latency chain overlaps between them
    for i2 in air.sequential(0, HD, 2 * V):
        for i in (i2, i2 + V):
            x0, x1, x2 = (hx[t * HD + i : t * HD + i + V] for t in range(3))
            xn = rnd[x3 + i : x3 + i + V]
            _conv((x0, x1, x2, xn), hx, y, HD * c, sf, i, fs)
            ho[i : i + V] = x1
            ho[HD + i : HD + i + V] = x2
            ho[2 * HD + i : 2 * HD + i + V] = xn


@air.function
def gdn_conv_cache2(hx, rnd, y, ho, sf, c):
    """gdn_conv_cache for two tokens: their new inputs a, b chunk c of a
    two-token round ([column][core][token][32 rows]); token 0 conv(x0, x1,
    x2, a), token 1 conv(x1, x2, a, b), into y [2][n]; the cache's next inputs
    ho = [x2, a, b]."""
    col = 8 * VC * (c % 4)
    for r in air.sequential(0, 4):
        for t in range(2):
            src = col + (2 * r + t) * VC
            ho[(1 + t) * HD + r * VC : (1 + t) * HD + r * VC + VC] = rnd[src : src + VC]
    n = y.shape[0] // 2
    # both tokens a trip: their latency chains overlap
    for i in air.sequential(0, HD, V):
        x = [hx[t * HD + i : t * HD + i + V] for t in range(3)]
        x += [ho[t * HD + i : t * HD + i + V] for t in (1, 2)]
        _conv(x[0:4], hx, y, HD * c, sf, i)
        _conv(x[1:5], hx, y, n + HD * c, sf, i)
    ho[0:HD] = hx[2 * HD : 3 * HD]


@air.function
def gdn_l2norm(y, a0, a1, st, c, scale):
    """y[128 c ..] /= its l2 norm, then *= 1/sqrt(128) when scale (a q head);
    a0, a1, st: f32 [16]."""
    at = HD * c
    a0[:] = 0.0
    a1[:] = 0.0
    for i in air.sequential(0, HD, 2 * V):
        v0 = _f(y[at + i : at + i + V])
        a0[:] = ops.fma(v0, v0, a0[:])
        v1 = _f(y[at + i + V : at + i + 2 * V])
        a1[:] = ops.fma(v1, v1, a1[:])
    st[:] = a0[:] + a1[:]
    st[0:1] = ops.reduce_add(st[:])
    st[0:1] = st[0:1] + 1e-6
    a0[:] = ops.rsqrt(_f(st[0:1]))
    # the q scale, or 1: exact on bf16
    st[1:2] = 1.0
    with air.ops.branch(scale == 1):
        st[1:2] = SCALE
    for i in air.sequential(0, HD, V):
        o = _bf(_f(y[at + i : at + i + V]) * a0[0:1])
        y[at + i : at + i + V] = _bf(_f(o) * st[1:2])


def adt_bytes(adt, blk):
    """adt = the bytes of blk's head: [A | dt bias] f32 in a bf16 block; adt:
    i8, 64 lanes."""
    for b in range(0, adt.shape[0], 64):
        adt[b : b + 64] = ops.bitcast(blk[b // 2 : b // 2 + 32], i8)


@air.function
def ab_activate(ab, adt):
    """ab[0:NV] = exp(A softplus(a + dt)), ab[NV:2 NV] = sigmoid(b), NV
    value heads, for each token of ab [tokens][2 NV]; adt: i8, the f32 [A (=
    -exp(A_log)) NV | dt bias NV]."""
    nv = adt.shape[0] // 8
    a_dt = adt.view_as(f32, [2 * nv])
    if ab.shape[0] == 2 * nv:
        _activate(ab, a_dt, nv, 0)
        return
    # tokens in a loop: one copy of the body, in the core's stack
    for t in air.sequential(0, ab.shape[0], 2 * nv):
        _activate(ab, a_dt, nv, t)


@air.function
def ab_activate_f32(ab, adt, *fs):
    """ab_activate with exp and sigmoid in float32 (exp_f32, sigmoid_f32),
    as Qwen4 runs it; one token; fs: an f32_math.Scratch's buffers."""
    nv = adt.shape[0] // 8
    a_dt = adt.view_as(f32, [2 * nv])
    s = F.Scratch.of(fs)
    # rolled: one copy of exp in the core's program
    for j in air.sequential(0, nv, V):
        d = _bf(ab[j : j + V] + a_dt[nv + j : nv + j + V])
        d = ops.minimum(ops.maximum(d, -87.0), 88.0)
        s.sf[:] = _f(_bf(ops.linear_approx(d, act_lut.SOFTPLUS, f32) * a_dt[j : j + V]))
        F._exp(*fs)
        ab[j : j + V] = _f(_bf(s.sf[:]))
    for j in air.sequential(nv, 2 * nv, V):
        s.sf[:] = ab[j : j + V]
        F.sigmoid_f32(*fs)
        ab[j : j + V] = s.sf[:]


def _activate(ab, a_dt, nv, t):
    for j in range(0, nv, V):
        i = t + j
        d = _bf(ab[i : i + V] + a_dt[nv + j : nv + j + V])
        d = ops.minimum(ops.maximum(d, -87.0), 88.0)
        g = _bf(ops.linear_approx(d, act_lut.SOFTPLUS, f32) * a_dt[j : j + V])
        # e^g as FLM's exp2_bf16_noLUT: clamp, times log2(e) in bf16, exp2
        g = ops.minimum(ops.maximum(g, -87.0), 88.0)
        ab[i : i + V] = _f(_bf(ops.exp2(_f(g) * LOG2_E)))
    # (tanh(x / 2) + 1) / 2
    for j in range(nv, 2 * nv, V):
        i = t + j
        th = _bf(ops.tanh(ab[i : i + V] * 0.5))
        ab[i : i + V] = (_f(th) + 1.0) * 0.5


@air.function
def gdn_pack(cv, ab, kvq, h):
    """kvq = [k_{h / VPK}, alpha_h | v_h, beta_h | q_{h / VPK}] of value head
    h, from cv = [q NK heads | k NK heads | v NV heads] (VPK value heads per
    key head); kvq: i8, three slots of SLOT bf16, alpha and beta f32."""
    nv = ab.shape[0] // 2
    _pack(cv, ab, kvq, h, nv, (cv.shape[0] // HD - nv) // 2, 0, 0)


@air.function
def gdn_pack_t(cv, ab, kvq, h, t):
    """gdn_pack of value head h of token t of cv [2][n], ab [2][2 NV]."""
    nv = ab.shape[0] // 4
    n = cv.shape[0] // 2
    _pack(cv, ab, kvq, h, nv, (n // HD - nv) // 2, n * t, 2 * nv * t)


def _pack(cv, ab, kvq, h, nv, nk, cvo, abo):
    slot = kvq.shape[0] // 6
    kb = kvq.view_as(bf16, [3 * slot])
    hk = cvo + HD * (h // (nv // nk))
    kb[0:HD] = cv[HD * nk + hk : HD * nk + hk + HD]
    hv = cvo + 2 * HD * nk + HD * h
    kb[slot : slot + HD] = cv[hv : hv + HD]
    kb[2 * slot : 2 * slot + HD] = cv[hk : hk + HD]
    kf = kvq.view_as(f32, [3 * slot // 2])
    kf[HD // 2 : HD // 2 + 1] = ab[abo + h : abo + h + 1]
    kf[(slot + HD) // 2 : (slot + HD) // 2 + 1] = ab[abo + nv + h : abo + nv + h + 1]
