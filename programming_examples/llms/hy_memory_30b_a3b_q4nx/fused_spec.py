# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B on the shared fused prefill device (shared/fused_prefill):
the spec build.py reads.

Every GEMM reads the bundle's Q4_K blocks in the device's layout of them
(Config.q4k, hostops.q4k_prefill), from the prefill's own copy of the dense
projections and of the experts. Attention: 32 query heads in two groups of 16
on columns 0 and 7, two KV heads each, head_dim 128, causal.

The shared expert has a routed expert's shape and runs as one more: expert
slot N_EXPERTS of a layer, every row routed to it with weight 1. Layer 0's
dense FFN is nine such experts (moe_block.py): slots 0-7 and the shared one.
"""

import sys
import types
from pathlib import Path

# llms/ is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill.build import attn_points  # noqa: E402

D_MODEL, DQ, DH = 2048, 4096, 128
HEADS, KV_HEADS = 32, 4
I = 768  # expert width
max_len = 4096


def npad(v):
    return -(-v // D.NR) * D.NR


# site -> (depth, output width)
SHAPES = {
    "qkv": (D_MODEL, DQ + 2 * KV_HEADS * DH),  # q | k | v
    "o": (DQ, D_MODEL),
    # experts' up | gate, interleaved per 128 rows as the decode's WE holds
    # them, and down
    "gu": (D_MODEL, 2 * I),
    "down": (I, D_MODEL),
}

# an expert's column blocks in the decode's WE: up | gate, then down
E_GROUPS = (2 * I // 128) * (D_MODEL // D.Q4K_COLS) + (D_MODEL // 128) * (
    I // D.Q4K_COLS
)
N_EXPERTS, TOP_K = 128, 8
# expert slots of a layer (the routed experts, then the shared one) and the
# slots a row takes
SLOTS, ROW_SLOTS = N_EXPERTS + 1, TOP_K + 1


def config(max_len):
    """The device for prompts of up to max_len tokens."""
    attn = D.Attn(
        col=0,
        dh=DH,
        lkp=32,
        kv_heads=KV_HEADS // 2,
        # the cores read an even number of blocks, so one past the last
        max_blocks=-(-max_len // 32) + 1,
    )
    return D.Config(
        attn={"a0": attn, "a1": attn._replace(col=7)},
        act="silu",
        ops={"a": ("a0", "a1")},
        q4k=True,
        # kmax: a group of small experts can hold a single chunk of every
        # routed expert (a group larger than kmax blocks is split). cap, per
        # kind: one single chunk per slot at most, and pairs for max_len *
        # ROW_SLOTS rows plus one per slot.
        experts=D.Experts(
            kmax=N_EXPERTS,
            cap=max_len * ROW_SLOTS // (2 * D.M) + SLOTS,
            stride=E_GROUPS,
            experts=SLOTS,
        ),
    )


CFG = config(max_len)
ATTN_POINTS = attn_points(HEADS)


def gemm_shapes():
    return sorted({(k, npad(n), 0, 3) for k, n in SHAPES.values()})


def expert_shapes():
    """The experts' GEMMs, run as "x" ops on runs of blocks."""
    return sorted({(k, npad(n), 0, 3) for k, n in (SHAPES["gu"], SHAPES["down"])})
