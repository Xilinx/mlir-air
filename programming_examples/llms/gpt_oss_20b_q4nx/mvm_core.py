# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS's GEMV steps for the decode array, as air.api ops: the attention
projections' and the LM head's Q4 blocks (fused_decode's proj_core at 128
columns), and the experts' MXFP4 blocks (FastFlowLM mvm_MXFP4). Blocks of 32
rows by 128 columns arrive as i16 words; the cores round toward -inf.

An MXFP4 block is e8m0 scales [4 groups][32 rows] (bytes), 384 bytes whose
first 64 hold the rows' biases (bf16, column block 0 only), then per row half
and group 16 runs of 16 bytes, each two columns of 16 rows. A byte's nibbles
look up two FP4 (e2m1) values as bf16, and a scale s is 2^(s - 128). Per
half and group, t = sum of the values times x in f32, a column at a time,
and acc += bf16(t) s with t rounded to nearest even, as FastFlowLM rounds
it."""

import types

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api._trace import current_herd
from air.api.types import bf16, f32, i8, i16, i32

import proj_core

COLS = 128
BLOCK_DTYPE = i16
ROWS, GROUPS = 32, 4
# in i16 words
BIAS_AT, DATA_AT = 64, 256

# the FP4 values' bf16 bits, by nibble
_FP4 = (
    0x0000,
    0x3F80,
    0x4000,
    0x4040,
    0x4080,
    0x40C0,
    0x4100,
    0x4140,
    0x0000,
    0xBF80,
    0xC000,
    0xC040,
    0xC080,
    0xC0C0,
    0xC100,
    0xC140,
)
# an e8m0 scale s: 2^(s - 128) as f32 bits, exact down to the subnormals
E8M0 = ops.Lut(
    [
        __import__("struct").unpack(
            "<I", __import__("struct").pack("<f", 2.0 ** (e - 128))
        )[0]
        for e in range(256)
    ],
    step_bits=0,
    dtype=i32,
    name="e8m0",
)
# a byte's two values, the low nibble's in the low half
FP4_PAIRS = ops.Lut(
    [(_FP4[b >> 4] << 16) | _FP4[b & 15] for b in range(256)],
    step_bits=0,
    dtype=i32,
    name="fp4_pairs",
)


class Scratch:
    """A core's working buffers, allocated once."""

    def __init__(self, scope):
        self.xs = air.alloc([COLS], bf16, scope=scope, vector=32)  # x's column block
        self.sums = proj_core.sums_buffer(scope)
        self.qs, self.ts, self.xg = proj_core.scratch(scope)
        # a run's 16 looked-up pairs, of each row half
        self.d = air.alloc([32], i32, scope=scope, vector=16)
        self.t = air.alloc([ROWS], f32, scope=scope, vector=16)
        self.sb = air.alloc([GROUPS * ROWS], i32, scope=scope, vector=16)


_NAMES = ("xs", "sums", "qs", "ts", "xg")
_MX_NAMES = ("d", "t", "sb")


@air.function
def _copy_block(x, xs, at):
    """xs = x[at : at + 128]: x is one of the array's inputs, of several
    sizes, and each size makes a function of its own."""
    for k in air.sequential(0, COLS // 32):
        xs[32 * k : 32 * k + 32] = x[at + 32 * k : at + 32 * k + 32]


@air.function
def _q4_unit(w, acc, *rest):
    *bufs, cb = rest
    sc = types.SimpleNamespace(**dict(zip(_NAMES, bufs)))
    with ops.branch(cb == 0):
        acc[:] = 0.0
    proj_core.group_sums(sc.xs, sc.sums, 0, COLS)
    proj_core.accumulate(
        sc.xs, w, acc, sc.sums, 0, False, None, COLS, bufs=(sc.qs, sc.ts, sc.xg)
    )


def q4_step(x, w, acc, cb, scratch=None):
    """acc += the Q4 block w against x's column block cb; cb == 0 starts
    the row."""
    sc = scratch or Scratch(current_herd().private())
    _copy_block(x, sc.xs, COLS * coerce_index(cb))
    _q4_unit(w, acc, *(getattr(sc, n) for n in _NAMES), cb)


def _f(v):
    return ops.cast(v, f32)


# FastFlowLM's kernel runs in the core's mode (toward -inf) and swaps in round
# to nearest even for itself
@air.function(rounding_mode="to_nearest_even")
def _mx_unit(x, w, acc, e8m0, fp4_pairs, *rest):
    *bufs, cb = rest
    sc = types.SimpleNamespace(**dict(zip(_MX_NAMES, bufs)))
    with ops.branch(cb == 0):
        acc[:] = _f(ops.bitcast(w[BIAS_AT : BIAS_AT + 32], bf16))
    # the scales, 2^(s - 128), as f32
    for q in range(GROUPS * ROWS // 16):
        sc.sb[16 * q : 16 * q + 16] = ops.lookup(
            ops.bitcast(w[8 * q : 8 * q + 8], i8), e8m0
        )
    x0 = COLS * cb
    for g in air.sequential(0, GROUPS):
        # both row halves' sums, two chains a column at a time
        for k in range(16):
            for h in range(2):
                at = DATA_AT + 128 * GROUPS * h + 128 * g + 8 * k
                d = sc.d[16 * h : 16 * h + 16]
                d[...] = ops.lookup(ops.bitcast(w[at : at + 8], i8), fp4_pairs)
            for c in range(2):
                o = x0 + 32 * g + 2 * k + c
                xv = x[o : o + 1]
                for h in range(2):
                    v = ops.bitcast(sc.d[16 * h + 8 * c : 16 * h + 8 * c + 8], bf16)
                    t = sc.t[16 * h : 16 * h + 16]
                    t[...] = ops.fma(_f(v), _f(xv), 0.0 if k == c == 0 else t)
        for h in range(2):
            at = ROWS * g + 16 * h
            r = acc[16 * h : 16 * h + 16]
            r[...] = ops.fma(
                _f(ops.cast(sc.t[16 * h : 16 * h + 16], bf16)),
                _f(ops.cast(ops.bitcast(sc.sb[at : at + 16], f32), bf16)),
                r,
            )


def mx_step(x, w, acc, cb, scratch=None):
    """acc += the MXFP4 block w against x's column block cb; cb == 0 starts
    the row from the block's biases."""
    sc = scratch or Scratch(current_herd().private())
    _mx_unit(
        x,
        w,
        acc,
        E8M0,
        FP4_PAIRS,
        *(getattr(sc, n) for n in _MX_NAMES),
        coerce_index(cb),
    )


def flush(acc, y):
    """y[16:48] = the row block as bf16, after the packet header's 16."""
    y[16 : 16 + ROWS] = ops.cast(acc[0:ROWS], bf16)
