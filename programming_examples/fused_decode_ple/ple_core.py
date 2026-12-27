# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Gemma4's per-layer-embedding (PLE) ops, as air.api ops: FastFlowLM's
proj_layer_embedding, gate_layer_embedding and per_layer_up.

A projection is block-streamed: a block is M_BLK outputs x K_BLK inputs,
[in][out], and its outputs accumulate in f32 (ple_zero, the mac per block,
ple_flush). The tails are the stages' norms, residuals and scales. The cores
round toward -inf."""

import functools

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8, i32

import act_lut
from rms_core import rms_factor

M_BLK, K_BLK = 32, 256
PLI_D = 256
EPS = 1e-6
LANES = 16


class Scratch:
    """The tails' working buffers: one i8 buffer and its views."""

    SIZE = 256

    def __init__(self, scope=None, raw=None):
        if raw is None:
            raw = air.alloc([self.SIZE], i8, scope=scope)
        self.raw = raw
        self.acc = raw.view_as(f32, [LANES], at=0, vector=LANES)
        self.ss = raw.view_as(f32, [1], at=64)
        self.bits = raw.view_as(i32, [1], at=128)
        self.r = raw.view_as(f32, [1], at=192)


def _f(x):
    return ops.cast(x, f32)


def _bf(x):
    return ops.cast(x, bf16)


def _bf16_const(x):
    """x as the kernels' bf16 constant: f32, then to nearest even."""
    return float(np.float32(x).astype(bfloat16))


@air.function(name="ple_mvm")
def _mvm(acc, w, x, at):
    for k in air.sequential(0, K_BLK):
        acc[:] = ops.fma(
            _f(w[k * M_BLK : k * M_BLK + M_BLK]), _f(x[at + k : at + k + 1]), acc[:]
        )


def ple_zero(acc):
    """acc = 0, before an output tile's blocks."""
    acc[:] = 0.0


def ple_mac(acc, w, x, at=0):
    """acc += w . x[at : at + K_BLK], for one block w."""
    _mvm(acc, w, x, at)


def ple_flush(y, acc, i):
    """Output tile i of y = acc as bf16."""
    y[i * M_BLK : i * M_BLK + M_BLK] = _bf(acc[:])


def _scale(y, n, s):
    y[0:n] = y[0:n] * s


def _add(y, b, n):
    y[0:n] = y[0:n] + b[0:n]


def _rms_norm(y, w, w_at, n, sc):
    """y = bf16(f32(y w[w_at:]) / rms(y)), in place."""
    rms_factor(sc.r, y, n, EPS, sc.acc, sc.ss, sc.bits)
    y[0:n] = _bf(_f(y[0:n]) * _f(w[w_at : w_at + n]) * sc.r[0:1])


@functools.cache
def _proj_tail(model_dim):
    @air.function(name="ple_proj_tail")
    def f(p, emb, norm_w, raw):
        n = p.shape[0]
        _scale(p, n, _bf16_const(model_dim**-0.5))
        _rms_norm(p, norm_w, 0, n, Scratch(raw=raw))
        _add(p, emb, n)
        _scale(p, n, _bf16_const(2**-0.5))

    return f


def ple_proj_tail(p, emb, norm_w, model_dim, sc):
    """proj_layer_embedding's tail on the projection p of the token
    embedding: scaled by model_dim^-0.5, normalized, plus this layer's
    embedding, scaled by 2^-0.5."""
    _proj_tail(model_dim)(p, emb, norm_w, sc.raw)


def ple_gate_act(g):
    """gate_layer_embedding's GELU, in place."""
    for i in air.sequential(0, g.shape[0], LANES):
        g[i : i + LANES] = ops.linear_approx(g[i : i + LANES], act_lut.GELU)


def ple_gate_into(packed, at, gate):
    """packed[at:] *= gate: the pli in the packed buffer, gated in place."""
    n = gate.shape[0]
    packed[at : at + n] = packed[at : at + n] * gate[0:n]


@air.function(name="ple_up_tail")
def _up_tail(y, res, w, scale, raw, w_at, scale_at):
    n = y.shape[0]
    _rms_norm(y, w, w_at, n, Scratch(raw=raw))
    _add(y, res, n)
    y[0:n] = y[0:n] * scale[scale_at : scale_at + 1]


def ple_up_tail(y, res, w, scale, sc, w_at=0, scale_at=0):
    """per_layer_up's tail: y = (res + rms_norm(y, w[w_at:])) *
    scale[scale_at]."""
    _up_tail(y, res, w, scale, sc.raw, w_at, scale_at)


def ple_up_tail_pk(y, packed, sc):
    """ple_up_tail, all three from packed = [residual | gate | w | scale]."""
    n = y.shape[0]
    ple_up_tail(y, packed, packed, packed, sc, n + PLI_D, 2 * n + PLI_D)


@air.function(name="ple_pf_out")
def ple_pf_out(p, fw, shared):
    """shared = [p | fw], written in one call: shared L1 to the gate core."""
    n, m = p.shape[0], fw.shape[0]
    shared[0:n] = p[0:n]
    shared[n : n + m] = fw[0:m]
