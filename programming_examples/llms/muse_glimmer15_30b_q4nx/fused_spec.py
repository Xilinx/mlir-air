# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B's prefill attention device (shared/fused_prefill),
beside the prefill's GEMM (f32_gemm.py) on a hw context of its own: 32 query
heads in four groups of 8, a group per column (columns 0 and 1 on KV head 0,
2 and 3 on KV head 1), head_dim 128, causal; the sliding-window layers' op
("s") keeps the last 2048 keys, the full layers' ("f") all of them, both on
the same groups. No GEMMs.

The two hw contexts take turns on the array (the GEMM has every column),
so the attention's time adds to the GEMMs': it takes as many
columns as it can. A group is a column, and its q, K / V and output are
three of the device's host buffers, of which it has 16 (aiecc): four
groups, so the two ops share them."""

import sys
import types
from pathlib import Path

# llms/ is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.muse_glimmer15_30b_q4nx import (  # noqa: E402
    muse_glimmer15_30b_q4nx_weights as W,
)
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill.build import attn_points  # noqa: E402

DH, HEADS, WINDOW = W.DH, W.NQ, W.WINDOW
max_len = 4096  # FastFlowLM's max_prefill_len for this model
COLS = 4  # a group of HEADS / COLS query heads per column


def config(max_len):
    """The attention device for prompts of up to max_len tokens."""
    attn = D.Attn(
        col=0,
        dh=DH,
        lkp=32,
        kv_heads=1,
        # the cores read an even number of blocks, so one past the last
        max_blocks=-(-max_len // 32) + 1,
    )
    cols = range(COLS)
    return D.Config(
        attn={f"a{c}": attn._replace(col=c) for c in cols},
        ops={op: tuple(f"a{c}" for c in cols) for op in "sf"},
        windows={"s": WINDOW},
    )


CFG = config(max_len)
ATTN_POINTS = attn_points(HEADS)


def gemm_shapes():
    return []
