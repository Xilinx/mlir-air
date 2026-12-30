# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The models on the run-time shape GEMM prefill (rt_prefill.py), with the
shape its builds are for: the GEMM kinds (rt_gemm.build), the up | gate
GEMM's column chunks and the attention kernels (rt_attn.build)."""

from typing import NamedTuple

from . import rt_attn
from . import rt_gemm as G


class RtDesc(NamedTuple):
    d: int
    dh: int
    heads: int
    kv_heads: int
    inter: int
    layers: int
    # an output gate projection the width of q's beside it, the q | gate |
    # k | v GEMM's second block of columns
    q_gate: bool = False
    window: int = 0  # sliding window of the layers that are not full
    max_len: int = 4096  # the longest prompt
    # a half's rows: a prompt runs in two halves of the smallest that holds it
    gms: tuple = (1024, 2048)
    # the most column groups an up | gate dispatch takes (its instruction
    # stream's buffer descriptors)
    max_groups: int = 18


class RtSpec(NamedTuple):
    kinds: tuple  # (kind, K piece, N, K) of each GEMM, rt_gemm.build's
    rt: dict  # op -> (kind, K, N): the ops' GEMMs
    gu_units: int  # up | gate column units of G.GU_UNIT gate | up columns
    gu_split: int  # up | gate dispatches a K piece, its columns in chunks
    glu_kt: int  # down's K tiles (its A, the GLU buffer)
    attn: tuple  # rt_attn.build's (seq, window, q0, q1, rows) of each kernel


def _gu_split(units, groups, max_groups):
    """The fewest chunks of the up | gate GEMM's columns: each an even number
    of units (whole K tiles of down's A) and at most max_groups column
    groups."""
    for c in range(1, units + 1):
        if units % c or groups % c or (units // c) % 2:
            continue
        if groups // c <= max_groups:
            return c
    raise ValueError(f"no chunking of {units} units in {groups} column groups")


def spec(desc):
    dq, dk = desc.heads * desc.dh, desc.kv_heads * desc.dh
    nqkv = dq * (2 if desc.q_gate else 1) + 2 * dk
    # units of G.GU_UNIT gate then up columns, an even number of them (whole
    # column groups)
    units = -(-desc.inter // (2 * G.GU_UNIT)) * 2
    rt = {
        "qgkv": ("rt_qkv", desc.d, nqkv),
        "o": ("rt_o", dq, desc.d),
        "gu": ("rt_gu", desc.d, 2 * G.GU_UNIT * units),
        "dn": ("rt_dn", desc.inter, desc.d),
    }
    kinds = tuple((k, G.RT_KP, G.padded_n(n), kk) for k, kk, n in rt.values())
    groups = G.padded_n(rt["gu"][2]) // G.GROUP
    return RtSpec(
        kinds,
        rt,
        units,
        _gu_split(units, groups, desc.max_groups),
        desc.inter // 64,
        tuple(rt_attn.variants(desc)),
    )


MODELS = {
    "muse_glimmer15_30b_q4nx": RtDesc(
        6656, 128, 32, 2, 19968, 52, q_gate=True, window=2048
    ),
}
