# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B's fused prefill device (shared/fused_prefill), as
Qwen3.6-35B-A3B's (qwen36_35b_a3b_q4nx/fused_spec.py) with Qwen4's GEMMs.

The GEMM is the row-split one (Config(rs=True), device._gemm_rs): the routed
experts read FastFlowLM's Q4_K blocks in the prefill's layout of them, the
dense matrices their Q8_0 blocks natively (prefill_pack.q8_rs). A dense
GEMM takes four 128-row chunks per dispatch (16 x 8 rows per core); an
expert block's rows pick mg. Alpha and beta (64 rows of the GDN input) are the
host's. As FastFlowLM's prefill, the GEMM has all 32 cores (8 columns) and
attention runs on the host (prefill.py), so the device has no attention op.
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

D_MODEL, DQ, DH = 2048, 4096, 256
HEADS, KV_HEADS = 16, 2
HCD, RANK = 4 * D_MODEL, 256  # the hyper-connection streams, the mixers' rank
QKV, Z = 8192, 4096  # Gated DeltaNet q | k | v, and z
I = 512  # routed and shared expert width
max_len = 4096


# site -> (depth, output width)
SHAPES = {
    "hc_down": (HCD, RANK),
    "hc_up": (RANK, HCD),
    "gdn_in": (D_MODEL, QKV + Z),  # q | k | v | z
    "attn_in": (D_MODEL, 2 * DQ + 2 * KV_HEADS * DH),  # q | gate | k | v
    "out": (DQ, D_MODEL),  # ssm_out, o_proj
    # the shared expert's up | gate, interleaved per 128 rows, and down
    "sgu": (D_MODEL, 2 * I),
    "sdn": (I, D_MODEL),
    # the routed experts' (Q4_K)
    "gu": (D_MODEL, 2 * I),
    "down": (I, D_MODEL),
}


def config(max_len):
    """The device for prompts of up to max_len tokens: the row-split GEMM on
    every column, no attention."""
    return D.Config(attn={}, act="silu", q4k=True, rs=True, gcol0=0, gnc=8)


CFG = config(max_len)
ATTN_POINTS = attn_points(HEADS)


EXPERT_SITES = ("gu", "down")


def rs_shapes():
    """(k, n, fmt, mg, form) of every row-split op: the dense Q8 sites on four
    chunks; the experts at every mg, the gate | up GEMM with the GLU drain
    writing the down GEMM's A (device.RS_GLU), the down reading it."""
    dense = {
        (k, n, D.FMT_Q8, D.RS_MG, D.RS_PLAIN)
        for s, (k, n) in SHAPES.items()
        if s not in EXPERT_SITES
    }
    form = {"gu": D.RS_GLU, "down": D.RS_GLU_A}
    experts = {
        (k, n, D.FMT_Q4K, mg, form[s])
        for s, (k, n) in SHAPES.items()
        if s in EXPERT_SITES
        for mg in range(1, D.RS_MG + 1)
    }
    return sorted(dense | experts)
