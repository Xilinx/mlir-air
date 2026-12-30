# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The attention units of the decodes on FastFlowLM's Qwen3.5 tile map: one KV
# head per unit, its qk core handing each block's scores to its kv core
# through shared L1. The arithmetic is fused_decode_gdn's attention
# (decode_attn_ops with e^x and the reciprocals looked up), with the values
# of a block's keys out of reach zeroed.
from ml_dtypes import bfloat16

from air import api as air
from air.api import bf16, f32
from air.api._index import coerce_index

from ....fused_decode import decode_attn_ops as ops
from .layer import herd as _herd

# the inline cores' spills; their L1 has room for them
STACK_SIZE = 5120

kv_fin, kv_fin_natural = ops.kv_fin, ops.kv_fin_natural


def qk_blk(q, k, m, s, blk, length, sc, tok=None):
    """Block blk's scores and softmax step, for a context of length keys; tok
    the score buffer's (empty, full) counting tokens."""
    ops.qk_blk(q, k, m, s, blk, coerce_index(length), sc, tok=tok)


def kv_blk(s, v, y, l, blk, length, sc, tok=None):  # noqa: E741
    """Block blk's values into y and l, for a context of length keys; tok the
    score buffer's (full, empty) counting tokens."""
    ops.kv_blk(s, v, y, l, blk, coerce_index(length), sc, tok=tok)


def herd(name, at, params=(), stack_size=STACK_SIZE):
    """A one-core attention herd, rounding as the engine's kernels did."""
    return _herd(
        name, at, params, rounding_mode="to_nearest_even", stack_size=stack_size
    )


def scratch(scope, dh, hg, heads, role, outline=False, **kw):
    """A qk (role "qk") or kv ("kv") core's temporaries and constants: dh the
    head dimension, hg the unit's query heads padded, heads the real ones.
    outline shares one kv_blk body among a core's calls; kw as
    decode_attn_ops.Scratch's."""
    return ops.Scratch(
        scope,
        dh,
        1,
        hg,
        heads,
        float(bfloat16(dh**-0.5)),
        seeded=True,
        lut=True,
        mask_v=True,
        outline=outline,
        role=role,
        **kw,
    )


def running_max(scope):
    """A qk core's running max."""
    return air.alloc([16], bf16, scope=scope, vector=16)


def kv_state(scope, sc):
    """A kv core's output sum y and denominator l."""
    y = air.alloc([sc.dh * sc.rows], f32, scope=scope, vector=32)
    l = air.alloc([8 * sc.rows], f32, scope=scope, vector=32)  # noqa: E741
    return y, l


def o_buffer(scope, sc):
    """A kv core's o, [DH / 8][rows][8]."""
    return air.alloc([sc.dh * sc.o_rows], bf16, scope=scope, vector=32)
