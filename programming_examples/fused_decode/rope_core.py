# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rope core's q/k bias and norm, RoPE, and V copy, as air.api ops."""

from pathlib import Path
import sys
import types

from air import api as air

# programming_examples/ is imported as the air_examples package.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[1])
]
from air_examples.rope_halfsplit.rope_halfsplit import rope_rotate  # noqa: E402

from rms_core import LANES, rms_norm  # noqa: E402

QK_NORM_EPS = 1e-6


def rope_compute(
    q,
    k,
    v,
    qkv,
    rope_w,
    scope,
    *,
    dh,
    rope_dim,
    kv_heads,
    q_per_group,
    q_pad,
    qk_norm=None,
    qkv_bias=False,
    weight_last=False,
):
    """q, k, v = RoPE(q), RoPE(k), v of one token's qkv = [q | k | v].

    rope_w holds the [cos | sin] table of rope_dim, followed by the q and k
    norm weights (qk_norm "head": one dh row each; "full": dq then dk) or the
    [q | k | v] bias. q gets q_pad zero heads after each group of q_per_group.
    The norm and the bias are applied to qkv in place.
    """
    dq = kv_heads * q_per_group * dh
    dk = kv_heads * dh
    if qkv_bias:
        for i in air.sequential(0, dq + 2 * dk, LANES):
            qkv[i : i + LANES] = rope_w[dh + i : dh + i + LANES] + qkv[i : i + LANES]
    norm = dict(eps=QK_NORM_EPS, scope=scope, weight_last=weight_last)
    if qk_norm == "head":
        rms_norm(qkv, qkv, rope_w, dh, w_off=dh, heads=dq // dh, **norm)
        rms_norm(qkv, qkv, rope_w, dh, w_off=2 * dh, off=dq, heads=kv_heads, **norm)
    elif qk_norm == "full":
        rms_norm(qkv, qkv, rope_w, dq, w_off=dh, **norm)
        rms_norm(qkv, qkv, rope_w, dk, w_off=dh + dq, off=dq, **norm)

    group = (q_per_group + q_pad) * dh
    for h in air.sequential(0, kv_heads):
        for g in air.sequential(0, q_per_group):
            rope_rotate(
                qkv,
                rope_w,
                q,
                dh,
                rope_dim,
                x_off=(h * q_per_group + g) * dh,
                out_off=h * group + g * dh,
            )
        for i in air.sequential(q_per_group * dh, group, LANES):
            q[h * group + i : h * group + i + LANES] = 0.0
    for h in air.sequential(0, kv_heads):
        rope_rotate(qkv, rope_w, k, dh, rope_dim, x_off=dq + h * dh, out_off=h * dh)
    for i in air.sequential(0, dk, LANES):
        v[i : i + LANES] = qkv[dq + dk + i : dq + dk + i + LANES]


def zero_qkv(q, k, v, dq, dk):
    """The defined q, k, v of a wave that has no attention."""
    for buf, n in ((q, dq), (k, dk), (v, dk)):
        for i in air.sequential(0, n, LANES):
            buf[i : i + LANES] = 0.0
