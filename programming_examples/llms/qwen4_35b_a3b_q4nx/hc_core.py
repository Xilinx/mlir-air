# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The HC core of the Qwen4 decode wave, as air.api ops: the four residual
streams res [HC][D] (float32) stay in its L1 for the wave, and it runs every
hyper-connection step around the layers' sublayers and the n-gram (PLE)
block, as FastFlowLM computes them (FLM_DLL/detail/qwen4_moe_npu/
qwen4_moe_forward.cpp hc_mix, hc_combine, ple_block):

  xn_s  = res_s / sqrt(mean(res_s^2) + eps) * norm_s       (hc_norm)
  gate  = up . silu(down . xn / HC)   the GEMV array; hc_down_acc between
          (down two streams at a time), the 1 / HC folded into its scales
  x     = (1 / HC) sum_s xn_s * sigmoid(gate_s)            (hc_mix; the
          array applies the sigmoid, gemv.q8h_step_sig)
  inj_s = 2 sigmoid(inject_s . xn / HC)                     (hc_inject)
  res_s += inj_s * out                                      (hc_combine)

The up projection's rows come permuted so that round r (512 rows) holds
columns 128 r .. 128 r + 127 of all four streams' gates, [stream][128]: the
mix finishes x's columns there, with xn recomputed in float32 from res (no
float32 copy of xn is kept). The inject dots run after x is sent, on res
(only the combine needs them; the core waits for the sublayer then). Host
records are float32 [REC]: a stream of norm weights, a stream's inject
weights for one target, a round's norm [HC][128], or a PLE record.

Float32 products are FastFlowLM's f32_math.h: mac16 (two bf16 limbs each,
three products), and the plain float32 product (sigmoid_f32, rsqrt_f32). A
reduction runs 16 lanes, as the kernels'. The loops are kept rolled: the
core's 16 KB of program memory holds every step. Round to nearest even.

st float32 [16]: [0, 4) 1 / rms of each stream, [4, 8) the inject sums,
then the combine weights, [8, 12) the PLE gates, [12, 16) the PLE norm
scales."""

import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api.types import bf16, f32, i8, i32  # noqa: E402
from air_examples.llms.shared.decode import sigmoid as SIG  # noqa: E402

D, HC, COLS, PC = 2048, 4, 128, 256
PCH = D // PC
REC = 2560  # a host record's floats (hc_host.REC)
MIX_PER_REC = 4  # mix rounds' norm columns a record (hc_host)
EPS = 1e-6
V, W = 16, 32  # a reduction's lanes; the native sigmoid's
# the stack the core needs: the n-gram block's native sigmoid
STACK_SIZE = 4608


def _f(x):
    return ops.cast(x, f32)


def _bf(x):
    return ops.cast(x, bf16)


# the scratch: (name, type, elements, lanes), views of one i8 buffer at
# 64-byte offsets, so that a function takes it as one argument
_LAYOUT = (
    [(n, bf16, W, V) for n in ("ah", "al", "bh", "bl")]
    + [(n, f32, V, V) for n in ("acc", "acc2", "acc3", "a", "l", "s")]
    + [(n, f32, V, V) for n in ("sg", "ec", "sv", "sf", "e")]
    + [("ni", i32, V, V), ("x", f32, W, W)]
    + [
        ("n_" + n, bf16, W, W)
        for n in "x mb fh fl th tl ph pl sc dh dl r0 rh rl".split()
    ]
    + [("n_" + n, f32, W, W) for n in "w m f u t p d q r v out".split()]
)
_AT, _SIZE = {}, 0
for _n, _t, _k, _v in _LAYOUT:
    _AT[_n] = _SIZE
    _SIZE += -(-_k * (2 if _t is bf16 else 4) // 64) * 64


class Scratch:
    """The HC core's working buffers: one i8 buffer and its views."""

    def __init__(self, scope=None, raw=None):
        if raw is None:
            raw = air.alloc([_SIZE], i8, scope=scope)
        self.raw = raw
        nat = {}
        for n, t, k, v in _LAYOUT:
            view = raw.view_as(t, [k], at=_AT[n], vector=v)
            if n.startswith("n_"):
                nat[n[2:]] = view
            else:
                setattr(self, n, view)
        self.nat = types.SimpleNamespace(**nat)
        # the native sigmoid's input and output, 16 lanes of its 32
        self.nv = raw.view_as(f32, [W], at=_AT["n_v"], vector=V)
        self.no = raw.view_as(f32, [W], at=_AT["n_out"], vector=V)


def _limbs(h, l, a, n):
    """h, l = the bf16 limbs of the f32 expression a, n lanes."""
    h[0:n] = _bf(a)
    l[0:n] = _bf(a - _f(h[0:n]))


def mac16(acc, a, b, n, sc):
    """acc + a b, a and b f32 as two bf16 limbs each: ah bh, then ah bl, then
    al bh (f32_math.h mac16). b may be a Python float."""
    _limbs(sc.ah, sc.al, a, n)
    ah, al = _f(sc.ah[0:n]), _f(sc.al[0:n])
    if isinstance(b, float):
        h = np.float32(b).astype(bfloat16)
        bh, bl = float(h), float((np.float32(b) - np.float32(h)).astype(bfloat16))
    else:
        _limbs(sc.bh, sc.bl, b, n)
        bh, bl = _f(sc.bh[0:n]), _f(sc.bl[0:n])
    return ops.fma(al, bh, ops.fma(ah, bl, ops.fma(ah, bh, acc)))


# ---- f32_math.h ----

EXP_C = [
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
]


@air.function(name="native32", minsize=True)
def _native(raw):
    SIG.native(Scratch(raw=raw).nat)


@air.function(name="rsqrt_f32", minsize=True)
def _rsqrt(raw):
    """sv[0] = rsqrt_f32(sg[15]): invsqrt, then two Newton steps."""
    sc = Scratch(raw=raw)
    m = sc.sg[15:16]
    sc.sv[:] = ops.rsqrt(_f(m))
    for _ in air.sequential(0, 2):
        sc.acc2[:] = (sc.sv[:] * sc.sv[:]) * m
        sc.sv[:] = sc.sv[:] * (1.5 - sc.acc2[:] * 0.5)


def rsqrt_f32(dst, m, sc):
    """dst = rsqrt_f32(m), m one f32."""
    sc.sg[15:16] = m
    _rsqrt(sc.raw)
    dst[...] = sc.sv[0:1]


def _exp(sc):
    """sf = exp_f32(sf)."""
    # min / max as aie::min / max: the sign of the difference in bf16
    sc.acc2[:] = ops.select(_bf(sc.sf[:] - 87.0) >= 0.0, 87.0, sc.sf[:])
    sc.acc2[:] = ops.select(_bf(sc.acc2[:] + 87.0) < 0.0, -87.0, sc.acc2[:])
    sc.acc2[:] = sc.acc2[:] * 1.44269504088896341
    # n = t to nearest even, as aie::to_fixed: by adding and taking away
    # 1.5 2^23 (|t| < 2^22)
    sc.e[:] = (sc.acc2[:] + 12582912.0) - 12582912.0
    sc.ni[:] = ops.cast(sc.e[:], i32)
    sc.acc2[:] = sc.acc2[:] - sc.e[:]
    for k in range(10):
        sc.ec[k : k + 1] = EXP_C[k]
    sc.e[:] = EXP_C[9]
    for k in air.sequential(0, 9):
        sc.e[:] = sc.e[:] * sc.acc2[:] + sc.ec[8 - k : 9 - k]
    sc.sf[:] = ops.bitcast(ops.bitcast(sc.e[:], i32) + (sc.ni[:] << 23), f32)


@air.function(name="sigmoid_f32", minsize=True)
def _sigmoid(raw):
    """sf = 1 / (1 + exp(-sf)): exp_f32, then recip_f32's bit-pattern guess
    and three Newton steps."""
    sc = Scratch(raw=raw)
    # -z: the product by -1 is the sign bit flipped
    sc.sf[:] = ops.bitcast(ops.bitcast(sc.sf[:], i32) ^ -0x80000000, f32)
    _exp(sc)
    sc.sf[:] = sc.sf[:] + 1.0
    sc.e[:] = ops.bitcast(0x7EF311C3 - ops.bitcast(sc.sf[:], i32), f32)
    for _ in air.sequential(0, 3):
        sc.e[:] = sc.e[:] * (2.0 - sc.sf[:] * sc.e[:])
    sc.sf[:] = sc.e[:]


# ---- kernels ----


@air.function(name="hc_load", minsize=True)
def _load(res, rec, s):
    for i in air.sequential(0, D, W):
        res[s * D + i : s * D + i + W] = rec[i : i + W]


def hc_load(res, rec, s, sc):
    """res_s = rec[0:D]: the wave's input."""
    _load(res, rec, s)


@air.function(name="hc_norm")
def _norm(xn2, res, rec, st, s, raw):
    sc = Scratch(raw=raw)
    r0, x0 = s * D, (s % 2) * D
    sc.acc[:] = 0.0
    for i in air.sequential(0, D, V):
        v = res[r0 + i : r0 + i + V]
        sc.acc[:] = mac16(sc.acc[:], v, v, V, sc)
    sc.sg[0:1] = ops.reduce_add(sc.acc[:])
    sc.sg[0:1] = sc.sg[0:1] * (1.0 / D) + EPS
    rsqrt_f32(st[s : s + 1], sc.sg[0:1], sc)
    for i in air.sequential(0, D, V):
        sc.acc3[:] = mac16(0.0, res[r0 + i : r0 + i + V], st[s : s + 1], V, sc)
        xn2[x0 + i : x0 + i + V] = _bf(mac16(0.0, sc.acc3[:], rec[i : i + V], V, sc))


def hc_norm(xn2, res, rec, st, s, sc):
    """xn2[D (s % 2) ..] = bf16(res_s / rms(res_s) * rec[0:D]); st[s] = 1 /
    rms(res_s): two streams to a buffer, the GEMV array's input."""
    _norm(xn2, res, rec, st, s, sc.raw)


@air.function(name="hc_down_acc")
def _down_acc(o, u, lo, s, raw):
    sc = Scratch(raw=raw)
    G = 128
    for g in range(2):
        for j in air.sequential(0, G, W):
            at = 2 * G * g + j
            sc.x[:] = _f(u[at : at + W]) + _f(u[at + G : at + G + W])
            with ops.switch(s > 0):
                sc.x[:] = sc.x[:] + lo[G * g + j : G * g + j + W]
            lo[G * g + j : G * g + j + W] = sc.x[:]
    with ops.switch(s > HC // 2 - 2):
        for i in air.sequential(0, 2 * G, W):
            sc.nat.v[:] = lo[i : i + W]
            _native(sc.raw)
            o[i : i + W] = _bf(mac16(0.0, lo[i : i + W], sc.nat.out[:], W, sc))


def hc_down_acc(o, u, lo, s, sc):
    """Part s of the down projection, the GEMV array's round u: [128 rows of
    stream 2 s | the same rows of stream 2 s + 1 | the next 128 rows of
    each] (hc_host.mixer_units): lo (float32) sums every row's partials over
    both parts, and after the second o = bf16(silu(lo)), the up projection's
    input."""
    _down_acc(o, u, lo, s, sc.raw)


@air.function(name="hc_inject")
def _inject(res, rec, st, j, raw):
    sc = Scratch(raw=raw)
    s, k = j // HC, j % HC
    sc.acc[:] = 0.0
    for i in air.sequential(0, D, V):
        sc.acc[:] = mac16(
            sc.acc[:], res[s * D + i : s * D + i + V], rec[i : i + V], V, sc
        )
    sc.sg[0:1] = ops.reduce_add(sc.acc[:])
    sc.sg[0:1] = st[s : s + 1] * sc.sg[0:1]
    with ops.switch(s > 0):
        sc.sg[0:1] = st[4 + k : 5 + k] + sc.sg[0:1]
    st[4 + k : 5 + k] = sc.sg[0:1]
    with ops.switch(j > HC * HC - 2):
        # lanes 4 .. 7 of 2 sigmoid(st), the other lanes unused
        sc.sf[:] = st[0:16]
        _sigmoid(sc.raw)
        sc.sf[:] = sc.sf[:] + sc.sf[:]
        st[4 : 4 + HC] = sc.sf[4 : 4 + HC]


def hc_inject(res, rec, st, j, sc):
    """Inject record j = s HC + k of a mixer: rec[0:D] = inject[k, stream s]
    * norm_s / HC, so st[4 + k] += st[s] (res_s . rec), = inject_k . xn /
    HC; after the last, the combine weights 2 sigmoid(that)."""
    _inject(res, rec, st, j, sc.raw)


@air.function(name="hc_mix")
def _mix(xo, g, res, rec, st, r, raw):
    sc = Scratch(raw=raw)
    nw = (r % MIX_PER_REC) * HC * COLS
    for i in air.sequential(0, COLS, V):
        sc.acc[:] = 0.0
        for s in air.sequential(0, HC):
            at, w = s * D + COLS * r + i, nw + s * COLS + i
            sc.acc3[:] = mac16(0.0, res[at : at + V], st[s : s + 1], V, sc)
            sc.acc3[:] = mac16(0.0, sc.acc3[:], rec[w : w + V], V, sc)
            sc.acc[:] = mac16(
                sc.acc[:], sc.acc3[:], _f(g[s * COLS + i : s * COLS + i + V]), V, sc
            )
        xo[COLS * r + i : COLS * r + i + V] = _bf(
            mac16(0.0, sc.acc[:], 1.0 / HC, V, sc)
        )


def hc_mix(xo, g, res, rec, st, r, sc):
    """Round r of the mix: g = sigmoid of the gates (the array's,
    gemv.q8h_step_sig) of columns 128 r .. of each stream [HC][128], rec =
    the norm weights of MIX_PER_REC rounds, round r's [HC][128] at (r %
    MIX_PER_REC) HC 128: xo's columns."""
    _mix(xo, g, res, rec, st, r, sc.raw)


@air.function(name="hc_sgate")
def _sgate(o, rec, raw):
    sc = Scratch(raw=raw)
    sc.acc[:] = 0.0
    for i in air.sequential(0, D, V):
        sc.acc[:] = mac16(sc.acc[:], _f(o[i : i + V]), rec[i : i + V], V, sc)
    sc.sg[0:1] = ops.reduce_add(sc.acc[:])
    o[0:1] = _bf(sc.sg[0:1])


def hc_sgate(o, rec, sc):
    """The shared expert's gate logit: o[0] = bf16(x . w), x = o (the mixed
    x, bf16 [D]), w = rec[0:D] (float32); the GLU core takes o[0]."""
    _sgate(o, rec, sc.raw)


@air.function(name="hc_combine")
def _combine(res, o, st, r, raw):
    sc = Scratch(raw=raw)
    n = 512
    for s in air.sequential(0, HC):
        for i in air.sequential(0, n, V):
            at = s * D + r * n + i
            res[at : at + V] = mac16(
                res[at : at + V], _f(o[i : i + V]), st[4 + s : 5 + s], V, sc
            )


def hc_combine(res, o, st, r, sc):
    """res_s[512 r .. 512 r + 512) += st[4 + s] o[0:512], every stream."""
    _combine(res, o, st, r, sc.raw)


@air.function(name="hc_combine_experts")
def _combine_experts(res, u, st, rg, raw):
    sc = Scratch(raw=raw)
    SL = 128
    g = rg % (D // SL)
    for i in air.sequential(0, SL, V):
        sc.acc3[:] = _f(u[i : i + V])
        for e in air.sequential(1, HC):
            sc.acc3[:] = sc.acc3[:] + _f(u[e * SL + i : e * SL + i + V])
        for s in air.sequential(0, HC):
            at = s * D + SL * g + i
            res[at : at + V] = mac16(
                res[at : at + V], sc.acc3[:], st[4 + s : 5 + s], V, sc
            )


def hc_combine_experts(res, u, st, rg, sc):
    """Row group rg % 16 of the routed experts' down projections (rg counts
    on through the turns), one expert a column (128 rows each), their routing
    weights already applied: res_s[128 (rg % 16) ..] += st[4 + s] sum_e
    u[128 e ..], every stream."""
    _combine_experts(res, u, st, rg, sc.raw)


def _ple_gate(res, rec, st, s, sc):
    """The PLE gate of stream s: rec = [a_s (D) | mean(value^2)], a_s =
    rms(key_s) nk_s nq_s / sqrt(D) (the host's), so that sc = a_s . res_s /
    rms(res_s); st[8 + s] = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))), st[12 +
    s] = st[8 + s] / sqrt(st[8 + s]^2 mean(value^2) + eps)."""
    r0 = s * D
    sc.acc[:] = 0.0
    sc.acc3[:] = 0.0
    for i in air.sequential(0, D, V):
        v = res[r0 + i : r0 + i + V]
        sc.acc[:] = mac16(sc.acc[:], v, v, V, sc)
        sc.acc3[:] = mac16(sc.acc3[:], v, rec[i : i + V], V, sc)
    q = sc.sg
    q[0:1] = ops.reduce_add(sc.acc3[:])
    q[1:2] = ops.reduce_add(sc.acc[:])
    q[1:2] = q[1:2] * (1.0 / D) + EPS
    rsqrt_f32(q[2:3], q[1:2], sc)
    q[0:1] = q[0:1] * q[2:3]  # sc
    x = q[0:1]
    q[3:4] = ops.select(x > 1e-6, x, ops.select(x < -1e-6, x * -1.0, 1e-6))
    rsqrt_f32(q[4:5], q[3:4], sc)
    q[4:5] = q[3:4] * q[4:5]
    mag = q[4:5]
    q[5:6] = ops.select(x > 0.0, mag, ops.select(x < 0.0, mag * -1.0, 0.0))
    sc.sf[:] = q[5:6]
    _sigmoid(sc.raw)
    st[8 + s : 9 + s] = sc.sf[0:1]
    g = st[8 + s : 9 + s]
    q[6:7] = g * g * rec[D : D + 1] + EPS
    rsqrt_f32(q[7:8], q[6:7], sc)
    st[12 + s : 13 + s] = g * q[7:8]


def _ple_conv(res, rec, st, c, sc):
    """PLE chunk c (stream c / PCH, columns PC (c % PCH) ..): rec = [value,
    nc_s, the conv taps w0 .. w3, n_s at P - 9, P - 6, P - 3] there, [9][PC];
    res_s += value g_s + silu(acc), acc = w3 n + w0 h9 + w1 h6 + w2 h3, n =
    value st[12 + s] nc_s."""
    s = c // PCH
    r0 = s * D + PC * (c % PCH)
    for i in air.sequential(0, PC, V):
        v = rec[i : i + V]
        sc.acc3[:] = mac16(0.0, v, st[12 + s : 13 + s], V, sc)
        sc.acc3[:] = mac16(0.0, sc.acc3[:], rec[PC + i : PC + i + V], V, sc)
        sc.acc[:] = mac16(0.0, rec[5 * PC + i : 5 * PC + i + V], sc.acc3[:], V, sc)
        for k in air.sequential(0, 3):
            sc.acc[:] = mac16(
                sc.acc[:],
                rec[(2 + k) * PC + i : (2 + k) * PC + i + V],
                rec[(6 + k) * PC + i : (6 + k) * PC + i + V],
                V,
                sc,
            )
        sc.a[:] = sc.acc[:]
        # sigmoid_fine(a) = s + s (1 - s) l: s the native sigmoid of bf16(a),
        # l = a - bf16(a)
        sc.nv[0:V] = sc.a[:]
        _native(sc.raw)
        sc.s[:] = sc.no[0:V]
        sc.l[:] = sc.a[:] - _f(_bf(sc.a[:]))
        sc.acc3[:] = mac16(0.0, sc.s[:], 1.0 - sc.s[:], V, sc)
        sc.acc3[:] = mac16(sc.s[:], sc.acc3[:], sc.l[:], V, sc)
        sc.acc[:] = mac16(0.0, v, st[8 + s : 9 + s], V, sc)
        sc.acc[:] = mac16(sc.acc[:], sc.a[:], sc.acc3[:], V, sc)
        res[r0 + i : r0 + i + V] = res[r0 + i : r0 + i + V] + sc.acc[:]


@air.function(name="ple_step", minsize=True)
def _ple_step(res, rec, st, i, raw):
    sc = Scratch(raw=raw)
    sc.ni[0:1] = ops.bitcast(rec[REC - 1 : REC], i32) & 0x7FFFFFFF
    with ops.branch(sc.ni[0] > 0):
        with ops.switch(i < HC):
            _ple_gate(res, rec, st, i, sc)
        with ops.switch(i > HC - 1):
            _ple_conv(res, rec, st, i - HC, sc)


def ple_step(res, rec, st, i, sc):
    """PLE record i of a layer: the gates (i < HC), then the chunks. Its last
    word is 1 on the n-gram layer; elsewhere the record is zeros, which add
    nothing, and the step returns at once."""
    _ple_step(res, rec, st, i, sc.raw)
