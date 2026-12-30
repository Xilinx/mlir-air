# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The mixer tiles of fused_decode_gdn, as air.api ops.

The three mixer phases land on the stage tile, which assembles them into
the buffer `mix` it shares with the conv tile (stage). The conv tile sends
the 16 heads' rows to the GDN herd and the attention gate to the
mixer-output tile (take), which forwards one of the two to the attention kv
cores by the wave (out):
  Gated DeltaNet wave (arm 1): the heads' [q k v | z | b a | pad] rows, b
      and a replaced by [beta | decay];
  attention wave (arm 2): sigmoid(gate) of the 8 heads.
Each side takes `mix` in one loop, which the lock around it brackets once
per wave."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16, i32

import gdn_math as gm
from decode_attn_ops import handoff

LAND = 3072  # rows per mixer phase
GDN_IN = 8704  # 16 heads x 544
GATE = 3072  # attention: the gate's offset in mix
DOUT = 2048  # the mixer output
HEAD_ROWS = 544  # q k v | z | b a (hi, lo) | pad
HEADS = 16
PRM = 3 * LAND  # a GDN layer's -exp(A_log), then dt_bias, f32
MIX = PRM + 64


def stage(lands, prm, mix):
    """mix = [the three landings | the layer's GDN parameters], in one loop:
    the loop is the one access the lock brackets."""
    for i in air.sequential(0, LAND, 32):
        for k, land in enumerate(lands):
            mix[k * LAND + i : k * LAND + i + 32] = land[i : i + 32]
        # (the parameters' two vectors in turn)
        mix[PRM + i % 64 : PRM + i % 64 + 32] = prm[i % 64 : i % 64 + 32]


class TakeScratch:
    def __init__(self, scope):
        def buf(n, dtype, lanes):
            return air.alloc([n], dtype, scope=scope, vector=lanes)

        self.words = buf(32, i32, 16)
        self.prmf = buf(32, f32, 16)
        self.b, self.a, self.sg, self.sp, self.dc, self.e, self.r = (
            buf(HEADS, f32, 16) for _ in range(7)
        )
        self.wb = buf(64, bf16, 32)
        self.gm = gm.Scratch(scope)


def _u16(x):
    return ops.cast(ops.bitcast(x, i16), i32) & 0xFFFF


def take(mix, xo, gate, arm, sc, tok=None):
    """xo[0:GDN_IN] = the GDN rows (xo holds MIX); on a GDN wave their b and
    a rows replaced by [beta | decay] as f32 words, on an attention wave
    gate = sigmoid(gate rows). tok = (full, empty) is held for the copy out
    of mix."""
    # all of mix in one loop, the one access the lock brackets: the GDN rows
    # (the gate rows within them) and, past them, the parameters
    with handoff(tok):
        for i in air.sequential(0, MIX, 32):
            xo[i : i + 32] = mix[i : i + 32]
    prm = xo[PRM : PRM + 64]
    with ops.switch(arm, cases=[1, 2]) as wave:
        pass
    with wave.case(1):
        # a head's b and a: the sums of its rows 512 + 513 and 514 + 515
        for h in air.sequential(0, HEADS):
            r = h * HEAD_ROWS + 512
            sc.b[h : h + 1] = ops.cast(xo[r : r + 1], f32) + ops.cast(
                xo[r + 1 : r + 2], f32
            )
            sc.a[h : h + 1] = ops.cast(xo[r + 2 : r + 3], f32) + ops.cast(
                xo[r + 3 : r + 4], f32
            )
        # the parameters' f32 words from their bf16 halves
        for j in air.sequential(0, 32):
            lo = _u16(prm[2 * j : 2 * j + 1])
            sc.words[j : j + 1] = lo | (_u16(prm[2 * j + 1 : 2 * j + 2]) << 16)
        sc.prmf[:] = ops.bitcast(sc.words[:], f32)
        sc.a[:] = sc.a[:] + sc.prmf[16:32]  # a + dt_bias
        # the wave's three exponentials through one code: 0 sigmoid(b), 1
        # softplus(a), 2 decay = exp(-exp(A_log) softplus(a))
        for k in air.sequential(0, 3):
            with ops.switch(k, cases=[0, 1]) as job:
                sc.gm.o[:] = sc.sp[:] * sc.prmf[0:16]
            with job.case(0):
                sc.gm.o[:] = gm.vmin(sc.b[:], 0.0 - sc.b[:])
            with job.case(1):
                sc.gm.o[:] = gm.vmin(sc.a[:], 0.0 - sc.a[:])
            gm.exp_v(sc.gm.o[:], sc.gm, sc.e)
            # 1 / (e + 1) for the sigmoid, 1 / (e + 2) for log1p
            gm.inv_v(sc.e[:] + ops.switch(k, [1.0, 2.0, 1.0]), sc.gm, sc.r)
            with ops.switch(k, cases=[0, 1]) as job:
                sc.dc[:] = sc.e[:]
            with job.case(0):
                sc.sg[:] = gm.sigmoid_tail(sc.b[:], sc.e[:], sc.r[:])
            with job.case(1):
                gm.log1p_v(sc.e[:], sc.r[:], sc.gm, sc.sp)
                sc.sp[:] = gm.vmax(sc.a[:], 0.0) + sc.sp[:]
                # softplus is a past 20
                past = ops.cast(20.0 - sc.a[:], bf16) < 0.0
                sc.sp[:] = ops.bitcast(
                    ops.select(past, gm.bits(sc.a[:]), gm.bits(sc.sp[:])), f32
                )
        # [beta | decay] over the b and a rows, beta through bf16
        sc.sg[:] = ops.cast(ops.cast(sc.sg[:], bf16), f32)
        sc.wb[0:32] = ops.bitcast(sc.sg[:], bf16)
        sc.wb[32:64] = ops.bitcast(sc.dc[:], bf16)
        for h in air.sequential(0, HEADS):
            r = h * HEAD_ROWS + 512
            xo[r : r + 2] = sc.wb[2 * h : 2 * h + 2]
            xo[r + 2 : r + 4] = sc.wb[32 + 2 * h : 32 + 2 * h + 2]
    with wave.case(2):
        for i in air.sequential(0, DOUT, 16):
            gm.sigmoid_v(ops.cast(xo[GATE + i : GATE + i + 16], f32), sc.gm, sc.gm.o)
            gate[i : i + 16] = ops.cast(sc.gm.o[:], bf16)


def out(g, gin, y, arm):
    """y = sigmoid(gate) on an attention wave, the GDN output otherwise."""
    with ops.switch(arm, cases=[2]) as wave:
        y[0:DOUT] = gin[0:DOUT]
    with wave.case(2):
        y[0:DOUT] = g[0:DOUT]
