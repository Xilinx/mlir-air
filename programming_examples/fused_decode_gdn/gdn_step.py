# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""fused_decode_gdn's Gated DeltaNet herd (column 3, 4 cores) as air.api ops:
the delta-rule step of one token, one call per 4096-word input chunk, one
4096-word output chunk per call. A token's output stream is the next token's
input stream (the host swaps the two buffers), so every chunk is written back
in full: the X chunk with its history shifted, a state unit updated, a magic
chunk unchanged.

Per Gated DeltaNet layer a core runs its 4 heads in turn; per head an X chunk
and the head's recurrent state in 8 units of 16 value columns. The call on the
head's last unit also writes the head's gated output to go.

  X   [(unused: the head's q k v | z | b a come in gx) | hist (3 x 384, the
      raw lin rows of the 3 previous tokens) | taps (4 x 384, oldest first) |
      -exp(A_log), dt_bias (f32) | . | norm weight (128)]
      out: the same chunk with hist' (rows t-2, t-1, t) in place of hist
  U   one state unit [hi | lo][64 k pairs][16 v][2]: the FP32 state as bf16
      hi + lo, rows interleaved by pairs
      out: the updated unit
A chunk with the magic tail (the wave's first chunk, which resets the
schedule, or a NOP that pads the wave to an even chunk count for the
double-buffered stream) is copied through.

Math: causal conv (FP32 accumulation, bf16 out) + SiLU (act_n.py); beta =
bf16(sigmoid(b)) and decay = exp(-exp(A_log) softplus(a + dt_bias)), both from
the mixer tile (gdn_mix.py); l2-normalised q (times DK^-0.5) and k as bf16;
the delta rule's dot products on the hi halves only. The gated RMSNorm:
bf16(bf16(w bf16(o / rms(o))) * silu(z)). The herd rounds to nearest even.
"""

import copy
import types

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api._value import Buffer
from air.api.types import bf16, f32, i8, i16, i32

import act_n
import gdn_math as gm

DK = DV = 128
U = 16
NU = DV // U
NCH = 3 * DK
OQKV, OZ, OBA, OHIST, OTAPS, ONW = 0, 384, 512, 544, 1696, 3264
GX_ROWS = 544  # a head's mixer rows: q k v | z | b a | pad
W = 4096
QSCALE = 0.08838834764831845  # DK^-0.5
RSQRT_SEED = 0x5F3759DF
# ctx: the head's qn, kn, v, z and norm weight, bf16
CQ, CK, CV, CZ, CW = 0, 128, 256, 384, 512
CTX_BYTES = 2 * 640


def ctx_alloc(scope):
    """The ctx buffer gdn_step takes: bytes, read as bf16 and as the 32-bit
    row pairs of qn and kn."""
    return air.alloc([CTX_BYTES], i8, scope=scope, vector=64)


class Scratch:
    """gdn_step's working buffers; they keep the head's o between calls."""

    def __init__(self, scope):
        def buf(n, dtype, v):
            return air.alloc([n], dtype, scope=scope, vector=v)

        self.flag = buf(16, i32, 16)
        self.cv = buf(NCH, bf16, 32)
        self.xb = buf(32, bf16, 32)
        self.acc = buf(32, f32, 32)
        self.k0, self.k1 = buf(32, f32, 32), buf(32, f32, 32)
        self.ss, self.rs, self.mult = (buf(16, f32, 16) for _ in range(3))
        self.h16, self.l16 = buf(16, bf16, 16), buf(16, bf16, 16)
        self.sh, self.sl = buf(32, bf16, 32), buf(32, bf16, 32)
        self.kv, self.d = buf(U, f32, 16), buf(U, f32, 16)
        self.uv = buf(U, bf16, 16)
        self.uvw = buf(U, i32, 16)
        self.uv2 = buf(2 * U, bf16, 32)
        self.dh, self.dl = buf(32, bf16, 32), buf(32, bf16, 32)
        self.prs = buf(16, i32, 16)
        self.a4 = buf(4 * 32, f32, 32)
        self.oa, self.ob = buf(32, f32, 32), buf(32, f32, 32)
        self.o16 = buf(U, f32, 16)
        self.y = buf(16, bf16, 16)
        self.rhv, self.rlv = buf(16, bf16, 16), buf(16, bf16, 16)
        self.zb, self.zs = buf(16, bf16, 16), buf(16, bf16, 16)
        # the head's o and gated o, 16 lanes at a time
        self.o, self.g = buf(DV, bf16, 16), buf(DV, bf16, 16)
        self.act = act_n.Scratch(scope)
        self.gm = gm.Scratch(scope)
        self.bf = gm.BfScratch(scope)


def _flat(obj):
    """obj's buffers in a fixed order, nested scratch and tuples included."""
    if isinstance(obj, Buffer):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return [b for o in obj for b in _flat(o)]
    if hasattr(obj, "__dict__"):
        return [b for k in sorted(vars(obj)) for b in _flat(vars(obj)[k])]
    return []


def _rebuild(obj, it):
    """obj's structure over the buffers `it` gives, in _flat's order."""
    if isinstance(obj, Buffer):
        return next(it)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_rebuild(o, it) for o in obj)
    if hasattr(obj, "__dict__"):
        new = copy.copy(obj)
        for k in sorted(vars(obj)):
            setattr(new, k, _rebuild(vars(obj)[k], it))
        return new
    return obj


def buffers(sc):
    """A Scratch's buffers."""
    return _flat(sc)


def _f(x):
    return ops.cast(x, f32)


def _u16(x):
    return ops.cast(ops.bitcast(x, i16), i32) & 0xFFFF


def _pair_bc(words, p):
    """The row pair p as 16 copies of its two bf16, 32 lanes."""
    return _f(ops.bitcast(words[p : p + 1], bf16))


def _ssq(x, sc):
    """sum of x[0:128]^2 into sc.ss[0], bf16 MACs."""
    sc.o16[:] = 0.0
    for i in range(0, DK, 16):
        sc.o16[:] = ops.fma(_f(x[i : i + 16]), _f(x[i : i + 16]), sc.o16[:])
    sc.ss[0:1] = ops.reduce_add(sc.o16[:])


def _rsqrt(x, sc, out):
    """1 / sqrt(x): the bit-trick seed, three Newton steps."""
    sc.gm.y[:] = x
    sc.gm.r[:] = ops.bitcast(RSQRT_SEED - (ops.bitcast(sc.gm.y[:], i32) >> 1), f32)
    sc.gm.x[:] = sc.gm.y[:] * 0.5
    for _ in air.sequential(0, 3):
        sc.gm.r[:] = sc.gm.r[:] * (1.5 - sc.gm.x[:] * (sc.gm.r[:] * sc.gm.r[:]))
    out[:] = sc.gm.r[:]


def _split(s, hi, lo):
    """s as bf16 hi + lo."""
    hi[:] = ops.cast(s, bf16)
    lo[:] = ops.cast(s - _f(hi[:]), bf16)


def _x_chunk(in_, gx, ctx, fs, out, sc):
    # the chunk, then the history shifted by this token's raw q | k | v
    out[0:W] = in_[0:W]
    out[OHIST : OHIST + 2 * NCH] = in_[OHIST + NCH : OHIST + 3 * NCH]
    out[OHIST + 2 * NCH : OHIST + 3 * NCH] = gx[OQKV : OQKV + NCH]
    # conv (bf16 out) + SiLU, 32 channels at a time
    for ch in air.sequential(0, NCH, 32):

        def tap(t, x):
            w = in_[OTAPS + t * NCH + ch : OTAPS + t * NCH + ch + 32]
            return _f(x[ch : ch + 32]), _f(w)

        hist = [in_[OHIST + t * NCH : OHIST + (t + 1) * NCH] for t in range(3)]
        x0, t0 = tap(0, hist[0])
        sc.acc[:] = x0 * t0
        for t in (1, 2):
            xt, tt = tap(t, hist[t])
            sc.acc[:] = ops.fma(xt, tt, sc.acc[:])
        xg, tg = tap(3, gx[OQKV : OQKV + NCH])
        sc.acc[:] = ops.fma(xg, tg, sc.acc[:])
        sc.xb[:] = ops.cast(sc.acc[:], bf16)
        sc.cv[ch : ch + 32] = act_n.silu(sc.xb[:], sc.act)
    # l2-norm factors of k (lane 0) and q (the rest, also times DK^-0.5)
    _ssq(sc.cv[0:DK], sc)
    sc.rs[:] = sc.ss[0:1]
    _ssq(sc.cv[DK : 2 * DK], sc)
    sc.rs[0:1] = sc.ss[0:1]
    _rsqrt(sc.rs[:] + 1e-6, sc, sc.rs)
    sc.mult[:] = QSCALE
    sc.mult[0:1] = 1.0
    sc.rs[:] = sc.rs[:] * sc.mult[:]
    _split(sc.rs[:], sc.h16, sc.l16)
    for dst, src, lane in ((CK, DK, 0), (CQ, 0, 1)):
        rh, rl = _f(sc.h16[lane : lane + 1]), _f(sc.l16[lane : lane + 1])
        for i in air.sequential(0, DK, 32):
            v = _f(sc.cv[src + i : src + i + 32])
            ctx[dst + i : dst + i + 32] = ops.cast(ops.fma(v, rl, v * rh), bf16)
    ctx[CV : CV + DV] = sc.cv[2 * DK : 2 * DK + DV]
    ctx[CZ : CZ + DV] = gx[OZ : OZ + DV]
    ctx[CW : CW + DV] = in_[ONW : ONW + DV]
    # beta and decay, f32, from the mixer tile in the rows of b and a
    for j in range(2):
        sc.prs[j : j + 1] = _u16(gx[OBA + 2 * j : OBA + 2 * j + 1]) | (
            _u16(gx[OBA + 2 * j + 1 : OBA + 2 * j + 2]) << 16
        )
    fs[0:2] = ops.bitcast(sc.prs[0:2], f32)


def _unit(in_, ctx, fs, out, u, sc):
    sh, sl = in_[0 : DK * U], in_[DK * U : 2 * DK * U]
    # kn^T S (hi half): two accumulators of row pairs
    sc.k0[:] = 0.0
    sc.k1[:] = 0.0
    for p in air.sequential(0, DK // 2, 2):
        r0, r1 = 2 * p * U, 2 * (p + 1) * U
        sc.k0[:] = ops.fma(_f(sh[r0 : r0 + 32]), _pair_bc(sc.knw, p), sc.k0[:])
        sc.k1[:] = ops.fma(_f(sh[r1 : r1 + 32]), _pair_bc(sc.knw, p + 1), sc.k1[:])
    sc.k0[:] = sc.k0[:] + sc.k1[:]
    pairs = sc.k0[0:32].reshape(U, 2)
    sc.kv[:] = pairs[:, 0] + pairs[:, 1]
    decay, beta = fs[1:2], fs[0:1]
    sc.d[:] = _f(ctx[CV + u * U : CV + u * U + U]) - sc.kv[:] * decay
    sc.uv[:] = ops.cast(sc.d[:] * beta, bf16)
    # uv with every lane doubled (the column's multiplier for both rows of a
    # pair): each bf16 in both halves of a 32-bit word
    sc.uvw[:] = ops.bitcast(_f(sc.uv[:]), i32) | _u16(sc.uv[:])
    sc.uv2[:] = ops.bitcast(sc.uvw[:], bf16)
    _split(decay, sc.sh[0:1], sc.sl[0:1])
    sc.dh[:] = sc.sh[0:1]
    sc.dl[:] = sc.sl[0:1]
    sc.oa[:] = 0.0
    sc.ob[:] = 0.0
    # four row pairs a trip (pair p holds rows 2 p and 2 p + 1), each step
    # over all four so that their chains overlap
    for p in air.sequential(0, DK // 2, 4):
        rows = [(p + k) * 2 * U for k in range(4)]
        ak = [sc.a4[32 * k : 32 * k + 32] for k in range(4)]
        dh, dl = _f(sc.dh[:]), _f(sc.dl[:])
        # S' = decay S + k u^T, as bf16 hi + lo
        for k, r in enumerate(rows):
            h, lo = _f(sh[r : r + 32]), _f(sl[r : r + 32])
            a = ops.fma(h, dl, ops.fma(lo, dh, h * dh))
            ak[k][...] = ops.fma(_f(sc.uv2[:]), _pair_bc(sc.knw, p + k), a)
        for k, r in enumerate(rows):
            n = ops.cast(ak[k], bf16)
            out[r : r + 32] = n
            out[DK * U + r : DK * U + r + 32] = ops.cast(
                ops.fma(-_f(n), 1.0, ak[k]), bf16
            )
        # q^T S'
        for k in range(4):
            acc = sc.oa if k % 2 == 0 else sc.ob
            acc[:] = ops.fma(_f(ops.cast(ak[k], bf16)), _pair_bc(sc.qnw, p + k), acc[:])
    sc.oa[:] = sc.oa[:] + sc.ob[:]
    pairs = sc.oa[0:32].reshape(U, 2)
    sc.o16[:] = pairs[:, 0] + pairs[:, 1]
    sc.o[u * U : u * U + U] = ops.cast(sc.o16[:], bf16)


def _gate_norm(ctx, sc):
    """The head's gated RMSNorm into sc.g, on bf16 MACs."""
    o, z, w = sc.o[0:DV], ctx[CZ : CZ + DV], ctx[CW : CW + DV]
    _ssq(o, sc)
    _rsqrt(sc.ss[0:1] * (1.0 / DV) + 1e-6, sc, sc.rs)
    _split(sc.rs[0:1], sc.sh[0:1], sc.sl[0:1])
    sc.rhv[:] = sc.sh[0:1]
    sc.rlv[:] = sc.sl[0:1]
    rh, rl = _f(sc.rhv[:]), _f(sc.rlv[:])
    for i in air.sequential(0, DV, 16):
        ov = _f(o[i : i + 16])
        sc.y[:] = ops.cast(ops.fma(ov, rl, ov * rh), bf16)
        sc.y[:] = ops.cast(_f(sc.y[:]) * _f(w[i : i + 16]), bf16)
        sc.zb[:] = z[i : i + 16]
        sc.zs[:] = gm.bf_silu(sc.zb[:], sc.bf)
        sc.g[i : i + 16] = ops.cast(_f(sc.y[:]) * _f(sc.zs[:]), bf16)


_SKEL = {}


def _views(ctxb, sc):
    """ctx as bf16, and qn and kn as 32-bit row pairs, the update's
    multipliers."""
    ctx = ctxb.view_as(bf16, [CTX_BYTES // 2], vector=32)
    sc.knw = ctxb.view_as(i32, [DK // 2], at=2 * CK, vector=16)
    sc.qnw = ctxb.view_as(i32, [DK // 2], at=2 * CQ, vector=16)
    return ctx


_GATE = ("o", "g", "o16", "ss", "rs", "sh", "sl", "rhv", "rlv", "y", "zb", "zs")
_GATE += ("gm", "bf")


def _gate_scratch(sc):
    return types.SimpleNamespace(**{n: getattr(sc, n) for n in _GATE})


# out of line and built for size: it runs once a head, and inlined its loop
# trips a scheduler fault in the backend
@air.function(name="gdn_gate_norm", minsize=True)
def _gate_norm_fn(ctxb, *bufs):
    _gate_norm(
        ctxb.view_as(bf16, [CTX_BYTES // 2], vector=32),
        _rebuild(_SKEL["gate"], iter(bufs)),
    )


@air.function(name="gdn_step")
def _step_fn(in_, gx, go, ctxb, fs, st, out, arm, *bufs):
    sc = _rebuild(_SKEL["step"], iter(bufs))
    ctx = _views(ctxb, sc)
    # a Gated DeltaNet wave (arm 1) runs the delta rule; on an attention
    # wave the call does nothing
    with ops.switch(arm, cases=[1]) as wave:
        pass
    with wave.case(1):
        sc.flag[0:4] = _u16(in_[W - 4 : W])
        sc.flag[4:5] = (
            (sc.flag[0:1] ^ 0x7AB1) | (sc.flag[1:2] ^ 0xC0DE) | (sc.flag[2:3] ^ 0x5EED)
        )
        sc.flag[5:6] = sc.flag[3:4] ^ 0xFACE
        with ops.switch(coerce_index(sc.flag[4].as_index()), cases=[0]) as chunk:
            _interpret(in_, gx, go, ctxb, ctx, fs, st, out, sc)
        with chunk.case(0):
            # a magic chunk is copied through; the wave's first starts over
            with ops.switch(coerce_index(sc.flag[5].as_index()), cases=[0]) as first:
                pass
            with first.case(0):
                st[0:2] = 0
            out[0:W] = in_[0:W]


def _interpret(in_, gx, go, ctxb, ctx, fs, st, out, sc):
    # st[0]: the chunk within the head (0 X, 1..NU state units), bounded so
    # that a stream that did not start with the reset chunk cannot index past
    # the core's buffers; st[1]: the head
    sc.flag[6:7] = ops.select(st[0:1] > NU, 0, st[0:1])
    sc.flag[6:7] = ops.select(sc.flag[6:7] < 0, 0, sc.flag[6:7])
    sc.flag[7:8] = st[1:2] & 3
    r = coerce_index(sc.flag[6].as_index())
    j = coerce_index(sc.flag[7].as_index())
    hx = gx[j * GX_ROWS : j * GX_ROWS + GX_ROWS]
    with ops.switch(r, cases=[0]) as kind:
        _unit(in_, ctx, fs, out, r - 1, sc)
    with kind.case(0):
        _x_chunk(in_, hx, ctx, fs, out, sc)
    with ops.switch(r, cases=[NU]) as last:
        st[0:1] = sc.flag[6:7] + 1
    with last.case(NU):
        # the head's gated output into go (the core's 4 heads, which go
        # on-chip to the mixer once per wave)
        _gate_norm_fn(ctxb, *_flat(_gate_scratch(sc)))
        go[j * DV : j * DV + DV] = sc.g[:]
        st[0:1] = 0
        st[1:2] = sc.flag[7:8] + 1


def gdn_step(in_, gx, go, ctx, fs, st, out, arm, sc):
    """One chunk: in_, out [4096] bf16; gx [4 x 544] bf16, the core's 4 heads'
    mixer rows; go [4 x 128] bf16, the core's heads' gated outputs; ctx from
    ctx_alloc; fs f32 [16], st i32 [16]; arm the wave's (1 a Gated DeltaNet
    wave); sc a Scratch."""
    _SKEL["step"], _SKEL["gate"] = sc, _gate_scratch(sc)
    _step_fn(in_, gx, go, ctx, fs, st, out, arm, *_flat(sc))
