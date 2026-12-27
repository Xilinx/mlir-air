# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The LM-head GEMV core's int4 dequant and multiply, as air.api ops.

A packet (lm_gemv.pack) is GN rows by GK inputs: nibbles
[GN/8][GK/8][8 k][8 n], then the bf16 scales and mins [GK/32][GN]. Each 8x8
(k, n) tile is w = bf16(q * scale + min), formed as (m - 128 s) + (128 + q) s
in f32, and multiplied lane by lane into an f32 accumulator [GN/8][8 k][8 n]
against x laid out as [k][8] (expand). flush sums its 8 k lanes per n. The
core rounds to nearest even."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i4, i16

GN, GK, GROUP = 64, 256, 32
NG = GK // GROUP
Q_BYTES = GN * GK // 2
# accumulate spills its chains
STACK_SIZE = 2048


class Scratch:
    """Each group's scales and mins, repeated over the 8 k lanes, and
    flush's sums."""

    def __init__(self, scope):
        def buf(n, dtype):
            return air.alloc([n], dtype, scope=scope, vector=64)

        self.sv, self.mv = buf(64 * NG, bf16), buf(64 * NG, bf16)
        self.sum = buf(64, f32)


def expand(x, xe, k):
    """xe[8 i + n] = x[i] for i < k."""
    for i in air.sequential(0, k // 8):
        xe[64 * i : 64 * i + 64].reshape(8, 8)[...] = (
            x[8 * i : 8 * i + 8].reshape(8, 1).broadcast_to(8, 8)
        )


@air.function(name="gemv_acc")
def _accumulate(w, s, xe, acc, sv, mv, kc):
    for nb in air.sequential(0, GN // 8):
        for g in range(NG):
            for b, at in ((sv, g * GN), (mv, (NG + g) * GN)):
                b[64 * g : 64 * g + 64].reshape(8, 8)[...] = (
                    s[at + 8 * nb : at + 8 * nb + 8].reshape(1, 8).broadcast_to(8, 8)
                )
        y = acc[64 * nb : 64 * nb + 64]
        # one chain per group: y is read and written once per four tiles
        for g in range(NG):
            sg = ops.cast(sv[64 * g : 64 * g + 64], f32)
            base = ops.fma(sg, -128.0, ops.cast(mv[64 * g : 64 * g + 64], f32))
            yg = y
            for t in range(GROUP // 8):
                q = 32 * (nb * GK // 8 + 4 * g + t)
                n = ops.cast(ops.bitcast(w[q : q + 32], i4), i16, signed=False)
                # bf16 128 + q
                wd = ops.cast(
                    ops.fma(ops.cast(ops.bitcast(n | 0x4300, bf16), f32), sg, base),
                    bf16,
                )
                x0 = 8 * (kc * GK + GROUP * g + 8 * t)
                yg = ops.fma(ops.cast(wd, f32), ops.cast(xe[x0 : x0 + 64], f32), yg)
            y[...] = yg


def accumulate(w, xe, acc, kc, sc):
    """acc += packet w times x[kc GK .. + GK), xe in expand's layout."""
    s = w.view_as(bf16, [2 * NG * GN], at=Q_BYTES)
    _accumulate(w, s, xe, acc, sc.sv, sc.mv, kc)


def flush(acc, out, j, sc):
    """out[j GN + n] = bf16(sum over k lanes of acc[n / 8][k][n % 8])."""
    a = acc.reshape(GN // 8, 8, 8)
    t = a[:, 0, :]
    for kk in range(1, 8):
        t = t + a[:, kk, :]
    sc.sum.reshape(GN // 8, 8)[...] = t
    out[GN * j : GN * j + GN] = ops.cast(sc.sum[:], bf16)
