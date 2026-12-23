# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One Gated DeltaNet decode step for one value head and one 32-wide chunk of
its value dimension, transcribed from FastFlowLM's
FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/kernels/
gate_delta_net_decode_128_128_128_32.cc. With the chunk's state S
[128 keys][32 values] (float32, key-major):

  u  = beta (v - alpha S^T k)
  S' = alpha S + k u^T
  o  = S'^T q

A head's inputs arrive as one buffer of three SLOT-wide slots: k then alpha
(the decay, already exponentiated) as a float32 in the next two bf16, v then
beta likewise, then q. Every float32 x bf16 product runs as bf16 limbs on the
multiply-accumulate (x ~= l0 + l1 [+ l2]), as FastFlowLM's
bf16_limb_math.hpp does; every bf16 rounding is the herd's.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32

DK = 128
DV = 128
VC = 32  # a core's chunk of the value dimension
SLOT = DV + 32


def _f(v):
    return ops.cast(v, f32)


def _bf(v):
    return ops.cast(v, bf16)


class Scratch:
    """The step's working vectors, VC lanes each."""

    NAMES = ("a0", "a1", "sk", "u", "o", "ns")
    NAMES += ("l0", "l1", "l2", "m0", "m1", "m2", "n0", "n1", "n2", "sc")

    def __init__(self, scope):
        def buf(dtype):
            return air.alloc([VC], dtype, scope=scope, vector=VC)

        for n in self.NAMES[:6]:
            setattr(self, n, buf(f32))
        for n in self.NAMES[6:15]:
            setattr(self, n, buf(bf16))
        self.sc = air.alloc([16], f32, scope=scope, vector=16)

    def buffers(self):
        return [getattr(self, n) for n in self.NAMES]

    @classmethod
    def of(cls, bufs):
        sc = cls.__new__(cls)
        for n, b in zip(cls.NAMES, bufs):
            setattr(sc, n, b)
        return sc


def _split2(x, l):
    """l[0], l[1] = x's two bf16 limbs (f32 x)."""
    l[0][:] = _bf(x)
    l[1][:] = _bf(ops.fma(-_f(l[0][:]), 1.0, x))


def _split3(x, l, r):
    """l[0..2] = x's three bf16 limbs; r: f32 scratch."""
    l[0][:] = _bf(x)
    r[:] = ops.fma(-_f(l[0][:]), 1.0, x)
    l[1][:] = _bf(r[:])
    l[2][:] = _bf(ops.fma(-_f(l[1][:]), 1.0, r[:]))


def _tri(acc, a, b, sign):
    """acc +- the six products of limbs a and b above the fp32 floor, in
    bf16_limb's order."""
    for i, j in ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)):
        ai = _f(a[i][:])
        acc = ops.fma(-ai if sign < 0 else ai, _f(b[j][:]), acc)
    return acc


@air.function(name="gdn_step")
def _step(si, so, kvq, out, *rest):
    *bufs, chunk, at = rest
    sc = Scratch.of(bufs)
    kq = kvq.view_as(bf16, [3 * SLOT], vector=VC)
    alpha = kvq.view_as(f32, [16], at=2 * DK)
    beta = kvq.view_as(f32, [16], at=2 * (SLOT + DV))

    # S^T k: S float32 in two limbs, k bf16-exact; one accumulator per limb
    sc.a0[:] = 0.0
    sc.a1[:] = 0.0
    for c in air.sequential(0, DK):
        s = si[VC * c : VC * c + VC]
        h0 = _bf(s)
        kc = _f(kq[c : c + 1])
        sc.a0[:] = ops.fma(kc, _f(h0), sc.a0[:])
        sc.a1[:] = ops.fma(kc, _f(_bf(ops.fma(-_f(h0), 1.0, s))), sc.a1[:])
    sc.sk[:] = sc.a1[:] + sc.a0[:]

    # u = beta v - (beta alpha) S^T k
    sc.sc[0:1] = beta[0:1] * alpha[0:1]
    vv = _f(kq[SLOT + VC * chunk : SLOT + VC * chunk + VC])
    _split3(beta[0:1], (sc.m0, sc.m1, sc.m2), sc.ns)
    u = 0.0
    for limb in (sc.m2, sc.m1, sc.m0):
        u = ops.fma(vv, _f(limb[:]), u)
    sc.u[:] = u
    _split3(sc.sc[0:1], (sc.m0, sc.m1, sc.m2), sc.ns)
    _split3(sc.sk[:], (sc.l0, sc.l1, sc.l2), sc.ns)
    sc.u[:] = _tri(sc.u[:], (sc.m0, sc.m1, sc.m2), (sc.l0, sc.l1, sc.l2), -1)
    # u's limbs into l0, l1 (the loop below takes them as u0, u1)
    _split2(sc.u[:], (sc.l0, sc.l1))

    # S' = alpha S + k u^T, and o = S'^T q with S' rounded to bf16
    _split3(alpha[0:1], (sc.m0, sc.m1, sc.m2), sc.ns)
    sc.o[:] = 0.0
    for c in air.sequential(0, DK):
        kc = _f(kq[c : c + 1])
        ns = ops.fma(kc, _f(sc.l1[:]), 0.0)
        ns = ops.fma(kc, _f(sc.l0[:]), ns)
        _split3(si[VC * c : VC * c + VC], (sc.n0, sc.n1, sc.n2), sc.ns)
        sc.ns[:] = _tri(ns, (sc.m0, sc.m1, sc.m2), (sc.n0, sc.n1, sc.n2), 1)
        so[VC * c : VC * c + VC] = sc.ns[:]
        qc = _f(kq[2 * SLOT + c : 2 * SLOT + c + 1])
        sc.o[:] = ops.fma(qc, _f(_bf(sc.ns[:])), sc.o[:])
    out[at : at + VC] = _bf(sc.o[:])


def gdn_step_h(si, so, kvq, out, chunk, h, scratch):
    """The step of head h into out[32 h ..]; kvq: the head's [k, alpha | v,
    beta | q] slots as an i8 buffer of 6 SLOT bytes; si, so: [DK][VC] float32
    (32-lane buffers); scratch: a Scratch. Its bf16 roundings are the
    herd's: a herd rounding downward gives FastFlowLM's (gdn_decode.o's)
    state and output bits."""
    _step(si, so, kvq, out, *scratch.buffers(), chunk, VC * h)


def gdn_step_ho(si, so, kvq, out, chunk, h, off, scratch):
    """gdn_step_h with head h's outputs at out[off + 32 h ..]."""
    _step(si, so, kvq, out, *scratch.buffers(), chunk, off + VC * h)
