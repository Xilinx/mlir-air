# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS's Q4 GEMV step for the decode array, as air.api ops: the
attention projections' and the LM head's blocks, fused_decode's proj_core
at 128 columns. Blocks of 32 rows by 128 columns arrive as i16 words; the
cores round toward -inf."""

import types

from air import api as air
from air.api import ops
from air.api._index import coerce_index
from air.api._trace import current_herd
from air.api.types import bf16, i16

import proj_core

COLS = 128
BLOCK_DTYPE = i16


class Scratch:
    """A core's working buffers, allocated once."""

    def __init__(self, scope):
        self.xs = air.alloc([COLS], bf16, scope=scope, vector=32)  # x's column block
        self.sums = proj_core.sums_buffer(scope)
        self.qs, self.ts, self.xg = proj_core.scratch(scope)


_NAMES = ("xs", "sums", "qs", "ts", "xg")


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
