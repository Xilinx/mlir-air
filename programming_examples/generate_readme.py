#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Generates programming_examples/README.md with an operator dashboard
# whose NPU1/NPU2 status indicators are derived from LIT test files.
#
# Usage:
#   python3 programming_examples/generate_readme.py
#
# Status logic per example directory (scanning *.lit files recursively):
#   - Has a .lit file with REQUIRES matching the NPU target AND no XFAIL → 🟢
#   - Has a .lit file with REQUIRES matching the NPU target AND has XFAIL → 🟡
#   - No .lit file matches the NPU target → ⚪
#
# REQUIRES tag mapping:
#   "ryzen_ai"      → matches BOTH NPU1 and NPU2
#   "ryzen_ai_npu1" → matches NPU1 only
#   "ryzen_ai_npu2" → matches NPU2 only

import json
import math
import os
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Example registry ──────────────────────────────────────────────────
# Category, human-readable name, directory path (relative to
# programming_examples/), and datatype are manually specified here
# because they cannot be reliably auto-detected from LIT files.

EXAMPLES = [
    {
        "category": "Element-wise",
        "name": "Element-wise Multiply",
        "path": "eltwise_mul",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Convolution",
        "name": "Conv1D (causal depthwise, k=3)",
        "path": "conv1d_depthwise",
        "datatypes": "bf16",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication",
        "path": "matrix_multiplication",
        "datatypes": "bf16, i16, i8",
    },
    {
        "category": "Linear Algebra",
        "name": "Vector-Matrix Multiplication",
        "path": "vector_matrix_multiplication",
        "datatypes": "bf16",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix-Vector Multiplication",
        "path": "matrix_vector_multiplication/bf16",
        "datatypes": "bf16",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix-Vector Multiplication (Cascade)",
        "path": "matrix_vector_multiplication/bf16_cascade",
        "datatypes": "bf16",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix-Vector Multiplication (AWQ int4)",
        "path": "matrix_vector_multiplication/int4_awq",
        "datatypes": "int4 weights / bf16 activations",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication (AWQ int4)",
        "path": "matrix_multiplication/int4_awq",
        "datatypes": "int4 weights / bf16 activations",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication (bf16 x bfp16ebs8)",
        "path": "matrix_multiplication/bf16_x_bfp16",
        "datatypes": "bf16 activations / bfp16ebs8 weights",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication (bfp16ebs8)",
        "path": "matrix_multiplication/bfp16",
        "datatypes": "bfp16ebs8",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication (bfp16ebs8, generated asm kernel)",
        "path": "matrix_multiplication/bfp16_generated_asm",
        "datatypes": "bfp16ebs8 in / f32 acc / bf16 out",
    },
    {
        "category": "Linear Algebra",
        "name": "Matrix Multiplication (ragged K, cascade)",
        "path": "matrix_multiplication/bf16_ragged_k",
        "datatypes": "bf16 in / f32 out",
    },
    {
        "category": "Linear Algebra",
        "name": "AXPY",
        "path": "axpy",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Element-wise",
        "name": "Element-wise Add",
        "path": "eltwise_add",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Element-wise",
        "name": "Element-wise Add (with L2)",
        "path": "eltwise_add_with_l2",
        "datatypes": "f32",
    },
    {
        "category": "Element-wise",
        "name": "Element-wise Add (bf16)",
        "path": "primitives/vector_examples/vector_add",
        "datatypes": "bf16",
    },
    {
        "category": "Element-wise",
        "name": "Element-wise Mul",
        "path": "primitives/vector_examples/vector_mul",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "SiLU",
        "path": "silu",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "GELU",
        "path": "gelu",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "Softmax",
        "path": "softmax",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "Sine / Cosine",
        "path": "sine_cosine",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "RELU",
        "path": "relu",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Activation/Math",
        "name": "Leaky RELU",
        "path": "leaky_relu",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Activation/Math",
        "name": "Sigmoid",
        "path": "sigmoid",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "Tanh",
        "path": "primitives/vector_examples/vector_tanh",
        "datatypes": "bf16",
    },
    {
        "category": "Activation/Math",
        "name": "Erf",
        "path": "primitives/vector_examples/vector_erf",
        "datatypes": "bf16, f32",
    },
    {
        "category": "Normalization",
        "name": "Layer Normalization",
        "path": "layer_norm",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "RMS Normalization",
        "path": "rms_norm",
        "datatypes": "bf16",
    },
    {
        "category": "Normalization",
        "name": "Weighted RMS Normalization",
        "path": "weighted_rms_norm",
        "datatypes": "bf16",
    },
    {
        "category": "Aggregation",
        "name": "Reduction (Add)",
        "path": "primitives/vector_examples/vector_reduce_add",
        "datatypes": "bf16",
    },
    {
        "category": "Pooling",
        "name": "MaxPool",
        "path": "primitives/vector_examples/vector_reduce_max",
        "datatypes": "bf16",
    },
    {
        "category": "Pooling",
        "name": "AveragePool",
        "path": "average_pool",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "Multi-Head Attention (LLaMA2)",
        "path": "llama2_mha",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "Attention (Decode)",
        "path": "attention_decode",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "SwiGLU",
        "path": "swiglu",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "FFN SwiGLU (Decode)",
        "path": "ffn_swiglu/decode",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "FFN SwiGLU (Prefill)",
        "path": "ffn_swiglu/prefill",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "RoPE (LUT-based)",
        "path": "rope_lut",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "RoPE (On-chip Sin/Cos)",
        "path": "rope_sincos",
        "datatypes": "bf16",
    },
    {
        "category": "LLM Kernels",
        "name": "Fused Superkernel Decode",
        "path": "fused_decode",
        "datatypes": "Q4NX weights / bf16 activations",
    },
    # fused_decode_ple (the per-layer-embedding fork of the above, driven by
    # llms/gemma4_e2b_q4nx) and fused_decode_gdn (the Gated DeltaNet fork,
    # driven by llms/qwen35_0_8b_q4nx) are deliberately NOT listed. The status
    # columns are derived from .lit files in the example's own directory, and
    # those engines hold none: a second lit there would build into the same
    # directory as the model-level compile gate and race it under the
    # unfiltered suite. A row
    # would therefore report "no NPU2 coverage" for an engine that is in fact
    # gated, which is worse than no row. Add one when it gets a test of its own.
    {
        "category": "Attention",
        "name": "Flash Attention (Dataflow)",
        "path": "flash_attention/dataflow_based",
        "datatypes": "bf16",
    },
    {
        "category": "Attention",
        "name": "Attention (Layer by Layer)",
        "path": "flash_attention/layer_by_layer",
        "datatypes": "bf16",
    },
    {
        "category": "Attention",
        "name": "Flash Attention (Kernel Fusion)",
        "path": "flash_attention/kernel_fusion_based",
        "datatypes": "bf16",
    },
    {
        "category": "Attention",
        "name": "Grouped Query Attention (GQA)",
        "path": "flash_attention/kernel_fusion_based",
        "datatypes": "bf16",
    },
    {
        "category": "Data Movement",
        "name": "Passthrough (DMA)",
        "path": "passthrough/passthrough_dma",
        "datatypes": "u8, i8, i16, u16, f32, bf16",
    },
    {
        "category": "Data Movement",
        "name": "Passthrough (Channel)",
        "path": "passthrough/passthrough_channel",
        "datatypes": "u8",
    },
    {
        "category": "Data Movement",
        "name": "Passthrough (Kernel)",
        "path": "passthrough/passthrough_kernel",
        "datatypes": "u8",
    },
    {
        "category": "Data Movement",
        "name": "Shim DMA 2D",
        "path": "shim_dma_2d",
        "datatypes": "i32",
    },
    {
        "category": "Data Movement",
        "name": "Data Transfer Transpose",
        "path": "data_transfer_transpose",
        "datatypes": "u32",
    },
    {
        "category": "Data Movement",
        "name": "Transpose (bf16)",
        "path": "data_transfer_transpose/dma_bf16",
        "datatypes": "bf16",
    },
    {
        "category": "Data Movement",
        "name": "Matrix Scalar Add",
        "path": "matrix_scalar_add",
        "datatypes": "i32",
    },
    {
        "category": "Communication",
        "name": "Channel Examples",
        "path": "channel_examples",
        "datatypes": "i32",
    },
    {
        "category": "Communication",
        "name": "3D Channel with Segment Unroll",
        "path": "channel_examples/channel_3d_segment_unroll",
        "datatypes": "i32",
    },
    {
        "category": "Communication",
        "name": "Broadcast Selective Capture",
        "path": "channel_examples/broadcast_selective_capture",
        "datatypes": "i32",
    },
    {
        "category": "Communication",
        "name": "Dual-Herd Packet Switch",
        "path": "channel_examples/dual_herd_packet_switch",
        "datatypes": "bf16",
    },
    {
        "category": "Communication",
        "name": "Multi-Segment Examples",
        "path": "multi_segment",
        "datatypes": "i32",
    },
    {
        "category": "Communication",
        "name": "Cascade Reduction",
        "path": "cascade_reduction",
        "datatypes": "i32",
    },
    {
        "category": "Memory",
        "name": "Segment Alloc",
        "path": "segment_alloc",
        "datatypes": "i32",
    },
    {
        "category": "Spatial",
        "name": "Segment Unroll",
        "path": "segment_unroll",
        "datatypes": "i32",
    },
    {
        "category": "Dataflow",
        "name": "Herd Dataflow",
        "path": "herd_dataflow",
        "datatypes": "bf16",
    },
    {
        "category": "Control Flow",
        "name": "Conditional Branching",
        "path": "conditional_branching",
        "datatypes": "i32",
    },
    {
        "category": "CNN",
        "name": "2D Convolution",
        "path": "conv2d",
        "datatypes": "i32",
    },
    {
        "category": "CNN",
        "name": "Conv2d 14x14",
        "path": "conv2d_14x14",
        "datatypes": "ui8/i8",
    },
    {
        "category": "CNN",
        "name": "Bottleneck",
        "path": "bottleneck",
        "datatypes": "bf16",
    },
    {
        "category": "ML Pipeline",
        "name": "MNIST-FC (Broadcast Bias Add)",
        "path": "mnist_fc/broadcast_bias_add",
        "datatypes": "f32",
    },
    {
        "category": "ML Pipeline",
        "name": "MNIST-FC (ReLU 2D)",
        "path": "mnist_fc/relu",
        "datatypes": "f32/bf16",
    },
    {
        "category": "ML Pipeline",
        "name": "MNIST-FC (Argmax)",
        "path": "mnist_fc/argmax",
        "datatypes": "f32\u2192i32",
    },
    {
        "category": "ML Pipeline",
        "name": "MNIST-FC (Integration)",
        "path": "mnist_fc/integration",
        "datatypes": "f32",
    },
    {
        "category": "Memory",
        "name": "Shared L1 Buffer (Multi-Herd)",
        "path": "shared_l1_multi_herd",
        "datatypes": "bf16",
    },
    {
        "category": "Memory",
        "name": "Shared L1 Buffer (Single-Herd)",
        "path": "shared_l1_single_herd",
        "datatypes": "bf16",
    },
    {
        "category": "Quantization",
        "name": "Dequant (AWQ int4\u2192bf16)",
        "path": "dequant_awq",
        "datatypes": "int4/bf16",
    },
    {
        "category": "Primitives",
        "name": "Scalar/Vector Operations",
        "path": "primitives",
        "datatypes": "various",
    },
]


def parse_lit_file(filepath):
    """Extract REQUIRES tags and XFAIL presence from a .lit file."""
    requires_tags = set()
    has_xfail = False
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            m = re.search(r"//\s*REQUIRES:\s*(.+)", line)
            if m:
                tags = [t.strip() for t in m.group(1).split(",")]
                requires_tags.update(tags)
            if re.search(r"//\s*XFAIL:", line):
                has_xfail = True
    return requires_tags, has_xfail


def get_npu_status(example_dir):
    """Scan all .lit files under example_dir and determine NPU1/NPU2 status.

    Returns (npu1_status, npu2_status) where each is one of:
        "pass"  → 🟢  (has matching .lit, no XFAIL)
        "xfail" → 🟡  (has matching .lit, but XFAIL)
        "none"  → ⚪  (no matching .lit)
    """
    npu1_best = "none"
    npu2_best = "none"

    for lit_path in sorted(example_dir.rglob("*.lit")):
        tags, has_xfail = parse_lit_file(lit_path)

        # Determine which NPU targets this .lit file covers
        is_generic = "ryzen_ai" in tags
        is_npu1 = "ryzen_ai_npu1" in tags or is_generic
        is_npu2 = "ryzen_ai_npu2" in tags or is_generic

        status = "xfail" if has_xfail else "pass"

        # "pass" beats "xfail" beats "none"
        if is_npu1:
            if status == "pass" or (status == "xfail" and npu1_best == "none"):
                npu1_best = status if npu1_best != "pass" else "pass"
        if is_npu2:
            if status == "pass" or (status == "xfail" and npu2_best == "none"):
                npu2_best = status if npu2_best != "pass" else "pass"

    return npu1_best, npu2_best


STATUS_EMOJI = {
    "pass": "\U0001f7e2",  # 🟢
    "xfail": "\U0001f7e1",  # 🟡
    "none": "\u26aa",  # ⚪
}


def generate_dashboard_table(base_url=""):
    """Generate the markdown table rows for the operator dashboard."""
    rows = []
    for ex in EXAMPLES:
        example_dir = SCRIPT_DIR / ex["path"]
        if not example_dir.is_dir():
            npu1, npu2 = "none", "none"
        else:
            npu1, npu2 = get_npu_status(example_dir)

        path = ex["path"]
        link = f"{base_url}{path}/"
        row = (
            f'| {ex["category"]} '
            f'| [{ex["name"]}]({link}) '
            f'| {ex["datatypes"]} '
            f"| {STATUS_EMOJI[npu1]} "
            f"| {STATUS_EMOJI[npu2]} "
            f"| [{path}/]({link}) |"
        )
        rows.append(row)
    return rows


# The cell colour comes from docs/assets/css/air.css; the title keeps the
# result readable on hover and in the page source.
_VERIFY_CELL = {
    s: f'<span class="air-verify-{s}" title="{s}"></span>'
    for s in ("pass", "fail", "skip")
}
_VERIFY_LEGEND = (
    "Verify (`make verify`): "
    '<span class="air-verify-key air-verify-pass">pass</span> '
    '<span class="air-verify-key air-verify-fail">fail</span> '
    '<span class="air-verify-key air-verify-skip">skipped</span>. '
    "&nbsp; — not measured."
)

# Models that are NOT autoregressive language models and so cannot share the
# LLM table. A vision-language-action policy emits one action chunk, not a token
# stream: it has no decode throughput to report and no KV depth to sweep, so two
# of the LLM table's three metrics are structurally inapplicable to it. It used
# to be listed there anyway, with a permanent em-dash under Decode.
#
# An explicit list rather than a heuristic. "decode_tokens_per_sec is null"
# would also match an LLM whose profile run half-failed, and quietly moving a
# broken LLM into the VLA table is a worse failure than maintaining one name.
_VLA_MODELS = frozenset({"smolvla", "smolvla_all"})

# Speech-to-text models: an encoder over a fixed audio window, then a short
# token stream. Their context is set by the audio, not by a prompt length, so
# they get their own table with the real-time factor next to TTFT and decode.
# Listed for the same reason as _VLA_MODELS.
_SPEECH_MODELS = frozenset({"whisper_v3_turbo_q4nx"})

# Decision models: one prefill per question and no decode, so the prefill table
# carries their whole measurement (its TTFT is the latency of one decision) and
# their verify status. Listed for the same reason as _VLA_MODELS.
_NO_DECODE_MODELS = frozenset({"d3_edge", "d3_lite_q4nx"})

# Records that are a variant of an example rather than an example of their own,
# mapped to the directory under llms/ that implements them. smolvla_all is
# smolvla with every stage on the NPU (run_npu2_profile_all.lit).
_MODEL_DIRS = {
    "smolvla_all": "smolvla",
    "qwen3_4b_dflash_b8": "dflash/qwen3_4b",
    "qwen3_4b_dflash_b16": "dflash/qwen3_4b",
    "qwen3_4b_dflare_b8": "dflash/qwen3_4b_dflare",
    "qwen3_4b_dflare_b16": "dflash/qwen3_4b_dflare",
    "qwen3_8b_dflash_b8": "dflash/qwen3_8b",
    "qwen3_8b_dflash_b16": "dflash/qwen3_8b",
    "qwen3_8b_dflare_b8": "dflash/qwen3_8b_dflare",
    "qwen3_8b_dflare_b16": "dflash/qwen3_8b_dflare",
    "llama31_8b_dflash_b8": "dflash/llama31_8b",
    "llama31_8b_dflash_b16": "dflash/llama31_8b",
    "gemma4_bolt_e4b_dflash_b8": "dflash/gemma4_bolt_e4b",
    "qwen3_coder_30b_a3b_dflash_b8": "dflash/qwen3_coder_30b_a3b",
    "gpt_oss_20b_dflash_b8": "dflash/gpt_oss_20b",
    "gpt_oss_20b_dflare_b8": "dflash/gpt_oss_20b_dflare",
}

# ── LLM model registry ────────────────────────────────────────────────
# Maps the perf.json "model" key (which matches the directory name under
# programming_examples/llms/) to the canonical HuggingFace repo id it
# implements. Specified manually — like EXAMPLES above — because the HF id
# cannot be reliably auto-detected (several models reference both base and
# instruct variants, and some load weights indirectly). Keep in sync with
# programming_examples/llms/hf_models.txt.
LLM_HF_MODELS = {
    # The d3 decision models. d3_lite_q4nx runs FastFlowLM's Q4K package of
    # vllm-sr/d3-lite, whose CPU runtime is its reference.
    "d3_edge": "vllm-sr/d3-edge",
    "d3_lite_q4nx": "FastFlowLM/D3-Lite-NPU2",
    "dflash/gemma4_bolt_e4b": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
    "dflash/gpt_oss_20b": "openai/gpt-oss-20b",
    "dflash/gpt_oss_20b_dflare": "openai/gpt-oss-20b",
    "dflash/llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "dflash/qwen3_4b": "Qwen/Qwen3-4B",
    "dflash/qwen3_4b_dflare": "Qwen/Qwen3-4B",
    "dflash/qwen3_8b": "Qwen/Qwen3-8B",
    "dflash/qwen3_8b_dflare": "Qwen/Qwen3-8B",
    "dflash/qwen3_coder_30b_a3b": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "gemma3_4b_q4nx": "FastFlowLM/Gemma3-4B-NPU2",
    "gemma4_e2b_q4nx": "FastFlowLM/Gemma4-E2B-IT-NPU2",
    "gemma4_e4b_q4nx": "FastFlowLM/Gemma4-E4B-IT-NPU2",
    "gemma4_e2b_vision": "unsloth/gemma-4-E2B-it",
    "gemma4_e4b_vision": "unsloth/gemma-4-E4B-it",
    "gpt_oss_20b_q4nx": "FastFlowLM/GPT-OSS-20B-NPU2",
    "llama31_8b_q4nx": "FastFlowLM/Llama-3.1-8B-NPU2",
    # Q4_0-quantized on load from an upstream bf16 checkpoint (LiquidAI
    # publishes no pre-quantized bundle), so this points at the source repo
    # rather than at an NPU2 bundle -- and that same repo is the bf16 verify
    # reference, as in the qwen25_3b_q4 / qwen25_7b_q4nx rows.
    "lfm2_1_2b_q4nx": "LiquidAI/LFM2-1.2B",
    "llama32_1b": "meta-llama/Llama-3.2-1B",
    "llama32_1b_q4nx": "FastFlowLM/Llama-3.2-1B-NPU2",
    "llama32_3b": "meta-llama/Llama-3.2-3B",
    "llama32_3b_q4nx": "FastFlowLM/Llama-3.2-3B-NPU2",
    "phi4_mini_q4nx": "FastFlowLM/Phi4-mini-Instruct-NPU2",
    "qwen25_0_5b": "Qwen/Qwen2.5-0.5B",
    "qwen25_1_5b": "Qwen/Qwen2.5-1.5B",
    "qwen25_3b": "Qwen/Qwen2.5-3B",
    # Q4_0-quantized on the host straight from an upstream bf16 checkpoint (no
    # pre-quantized Qwen bundle exists), so this points at a Qwen repo rather
    # than at a FastFlowLM NPU2 bundle like the Llama/Gemma Q4NX rows. It is the
    # Instruct variant -- the example's own default (MODEL_DEFAULT in
    # qwen25_3b_q4_prefill.py) -- not the base repo the qwen25_3b row above uses.
    "qwen25_3b_q4": "Qwen/Qwen2.5-3B-Instruct",
    # Q4NX, but FastFlowLM has not published a Qwen2.5-7B NPU2 bundle, so the
    # weights are quantized on load from the Instruct checkpoint -- which is
    # also the verify reference, as in the qwen25_3b_q4 row.
    "qwen25_7b_q4nx": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3_0_6b": "Qwen/Qwen3-0.6B",
    "qwen3_1_7b": "Qwen/Qwen3-1.7B",
    "qwen3_4b": "Qwen/Qwen3-4B",
    "qwen3_4b_q4nx": "FastFlowLM/Qwen3-4B-NPU2",
    "qwen3_8b_q4nx": "FastFlowLM/Qwen3-8B-NPU2",
    "qwen35_0_8b_q4nx": "FastFlowLM/Qwen3.5-0.8B-NPU2",
    "qwen36_35b_a3b_q4nx": "FastFlowLM/Qwen3.6-35B-A3B-NPU2",
    "qwen4_35b_a3b_q4nx": "FastFlowLM/Qwen4-35B-A3B-NPU2",
    "qwen38_27b_q4nx": "FastFlowLM/Qwen3.8-27B-NPU2",
    "hy_memory_30b_a3b_q4nx": "FastFlowLM/Hy-Memory-30B-A3B-NPU2",
    # no pre-quantized bundle: the example quantizes this checkpoint to Q4_K once
    "qwen3_coder_30b_a3b_q4k": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "smollm2_1_7b": "HuggingFaceTB/SmolLM2-1.7B",
    "smolvla": "lerobot/smolvla_base",
    "whisper_v3_turbo_q4nx": "openai/whisper-large-v3-turbo",
}

# Pinned so each link shows the code that was reimplemented, not whatever
# that file has become since.
_FLM_BLOB = (
    "https://github.com/ROCm/FastFlowLM/blob/e2d0144fb868018f9777ae661daa0d6163932974"
    "/src/common/"
)
_FLM_SRC = _FLM_BLOB + "AutoModel/modeling_{}.cpp"
# Qwen3.6 came after that pin: its file at the commit the port followed.
_FLM_QWEN36 = (
    "https://github.com/ROCm/FastFlowLM/blob/1b5585bd1a18d4b2fbe360963b2156a966c73f0d"
    "/src/common/AutoModel/modeling_qwen3_6_moe.cpp"
)
# Qwen3.8 likewise.
_FLM_QWEN38 = (
    "https://github.com/ROCm/FastFlowLM/blob/209282cb91722936a6a9a8b3de045f100d0f0225"
    "/src/common/AutoModel/modeling_qwen3_8mtp.cpp"
)
# Qwen4 likewise: its NPU forward pass, which the decode and prefill follow.
_FLM_QWEN4 = (
    "https://github.com/ROCm/FastFlowLM/blob/cff96dc6418ec341c25feaa6d93d25a218ebeaeb"
    "/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_forward.cpp"
)
# Hy-Memory likewise.
_FLM_HY_MEMORY = (
    "https://github.com/ROCm/FastFlowLM/blob/b05804bcc26e818109e05881e7ae37f3a56ec127"
    "/src/common/AutoModel/modeling_hy_memory.cpp"
)

# Per record: the upstream model's HF name, the weight format, and the
# FastFlowLM modeling file the design reimplements (None if it is not a
# FastFlowLM reimplementation): an AutoModel name, a path under src/common/
# for a model outside AutoModel, or a full URL for a file newer than the pin.
# Records missing here render under their own key.
LLM_DISPLAY = {
    "d3_edge": ("d3-edge", "bf16", "qwen3_5vl"),
    "d3_lite_q4nx": ("d3-lite", "Q4NX", "qwen3_5vl"),
    "gemma3_4b_q4nx": ("gemma-3-4b-it", "Q4NX", "gemma3"),
    "gemma4_e2b_q4nx": ("gemma-4-E2B-it", "Q4NX", "gemma4e"),
    "gemma4_e4b_q4nx": ("gemma-4-E4B-it", "Q4NX", "gemma4e"),
    "gemma4_e2b_vision": ("gemma-4-E2B-it", "Q4NX, bf16 vision", "gemma4e"),
    "gemma4_e4b_vision": ("gemma-4-E4B-it", "Q4NX, bf16 vision", "gemma4e"),
    "gpt_oss_20b_q4nx": ("gpt-oss-20b", "Q4NX, MXFP4 experts", "gpt_oss"),
    "lfm2_1_2b_q4nx": ("LFM2-1.2B", "Q4_0", "lfm2"),
    "llama31_8b_q4nx": ("Llama-3.1-8B-Instruct", "Q4NX", "llama3"),
    "llama32_1b": ("Llama-3.2-1B", "bf16", None),
    "llama32_1b_q4nx": ("Llama-3.2-1B-Instruct", "Q4NX", "llama3"),
    "llama32_3b": ("Llama-3.2-3B", "bf16", None),
    "llama32_3b_q4nx": ("Llama-3.2-3B-Instruct", "Q4NX", "llama3"),
    "phi4_mini_q4nx": ("Phi-4-mini-instruct", "Q4NX", "phi4"),
    "qwen25_0_5b": ("Qwen2.5-0.5B", "bf16", None),
    "qwen25_1_5b": ("Qwen2.5-1.5B", "bf16", None),
    "qwen25_3b": ("Qwen2.5-3B", "bf16", None),
    "qwen25_3b_q4": ("Qwen2.5-3B-Instruct", "Q4_0", "qwen2"),
    "qwen25_7b_q4nx": ("Qwen2.5-7B-Instruct", "Q4NX", "qwen2"),
    "qwen3_0_6b": ("Qwen3-0.6B", "bf16", None),
    "qwen3_1_7b": ("Qwen3-1.7B", "bf16", None),
    "qwen3_4b": ("Qwen3-4B", "bf16", None),
    "qwen3_4b_q4nx": ("Qwen3-4B", "Q4NX", "qwen3"),
    "qwen3_8b_q4nx": ("Qwen3-8B", "Q4NX", "qwen3"),
    "qwen35_0_8b_q4nx": ("Qwen3.5-0.8B", "Q4NX", "qwen3_5vl"),
    "qwen36_35b_a3b_q4nx": ("Qwen3.6-35B-A3B", "Q4NX, Q4_K experts", _FLM_QWEN36),
    "qwen4_35b_a3b_q4nx": ("Qwen4-35B-A3B", "Q4NX, Q4_K experts", _FLM_QWEN4),
    "qwen38_27b_q4nx": ("Qwen3.8-27B", "Q4NX", _FLM_QWEN38),
    "hy_memory_30b_a3b_q4nx": (
        "Hy-Memory-30B-A3B",
        "Q4NX, Q4_K experts",
        _FLM_HY_MEMORY,
    ),
    "qwen3_coder_30b_a3b_q4k": ("Qwen3-Coder-30B-A3B-Instruct", "Q4_K", None),
    "smollm2_1_7b": ("SmolLM2-1.7B", "bf16", None),
    "qwen3_4b_dflash_b8": ("Qwen3-4B", "Q4NX", None),
    "qwen3_4b_dflash_b16": ("Qwen3-4B", "Q4NX", None),
    "qwen3_4b_dflare_b8": ("Qwen3-4B", "Q4NX", None),
    "qwen3_4b_dflare_b16": ("Qwen3-4B", "Q4NX", None),
    "qwen3_8b_dflash_b8": ("Qwen3-8B", "Q4NX", None),
    "qwen3_8b_dflash_b16": ("Qwen3-8B", "Q4NX", None),
    "qwen3_8b_dflare_b8": ("Qwen3-8B", "Q4NX", None),
    "qwen3_8b_dflare_b16": ("Qwen3-8B", "Q4NX", None),
    "llama31_8b_dflash_b8": ("Llama-3.1-8B-Instruct", "Q4NX", None),
    "llama31_8b_dflash_b16": ("Llama-3.1-8B-Instruct", "Q4NX", None),
    "gemma4_bolt_e4b_dflash_b8": ("Nemotron-3.5-Bolt-E4B", "Q4NX", None),
    "qwen3_coder_30b_a3b_dflash_b8": ("Qwen3-Coder-30B-A3B-Instruct", "Q4_K", None),
    "gpt_oss_20b_dflash_b8": ("gpt-oss-20b", "Q4NX, MXFP4 experts", None),
    "gpt_oss_20b_dflare_b8": ("gpt-oss-20b", "Q4NX, MXFP4 experts", None),
    "smolvla": ("smolvla_base", None, None),
    "smolvla_all": ("smolvla_base, all stages on NPU", None, None),
    "whisper_v3_turbo_q4nx": (
        "whisper-large-v3-turbo",
        "Q4NX",
        "whisper/modeling_whisper.cpp",
    ),
}

# bf16 decoders the nightly still runs for coverage (their code is what the
# Q4NX models import) but no longer publishes: plain bf16 GEMVs and host
# attention make their numbers a statement about neither the NPU nor a
# product. Their rows stay in the history; the page and the history chart
# skip them.
LLM_UNPUBLISHED = frozenset(
    {
        "llama32_1b",
        "llama32_3b",
        "qwen25_0_5b",
        "qwen25_1_5b",
        "qwen25_3b",
        "qwen3_0_6b",
        "qwen3_1_7b",
        "qwen3_4b",
        "smollm2_1_7b",
    }
)


def _published(recs):
    return [d for d in recs if d.get("model") not in LLM_UNPUBLISHED]


# The affine-Q4 profiles measure fixed full-input requests, not the short chat
# prompts of older profiles. Include P/C in each label and keep every config's
# history separate. Model metadata is the same source used by the CI driver.
# Per-configuration ID -> (module, P), for the prefill curve those profiles make.
_CONFIG_PREFILL = {}
for _affine_module in (
    "granite33_2b_q4nx",
    "smollm3_3b_q4nx",
    "olmo2_1b_q4nx",
    "openelm_1b_q4nx",
    "phi2_2_7b_q4nx",
    "mistral7b_v03_q4nx",
):
    _affine_spec = json.loads(
        (Path(__file__).parent / "llms" / _affine_module / "model.json").read_text()
    )
    LLM_HF_MODELS[_affine_module] = _affine_spec["checkpoint"]
    # The decode sweep's rows, under the bare module name.
    LLM_DISPLAY[_affine_module] = (_affine_spec["name"], "Affine Q4", None)
    for _p, _c in _affine_spec["configurations"]:
        _id = f"{_affine_module}_p{_p}_c{_c}"
        _MODEL_DIRS[_id] = _affine_module
        LLM_DISPLAY[_id] = (f"{_affine_spec['name']} (P{_p}/C{_c})", "Affine Q4", None)
        _CONFIG_PREFILL[_id] = (_affine_module, _p)


# The machines results are measured on, keyed as history rows store them
# (publish_offline.py --hardware). A row without the field is the nightly
# runner's.
HARDWARE = json.loads(
    (SCRIPT_DIR / "llms" / "bench" / "hardware.json").read_text(encoding="utf-8")
)
_NIGHTLY_HARDWARE = next(k for k, v in HARDWARE.items() if v.get("nightly"))


def _hardware(row):
    return row.get("hardware") or _NIGHTLY_HARDWARE


def hardware_label(key):
    return HARDWARE.get(key, {}).get("label", key)


def _source(row):
    """Where a history row was measured: the nightly runner unless marked
    offline, and on which hardware."""
    return {
        "source": row.get("source", "nightly"),
        "runner": row.get("runner", ""),
        "hardware": _hardware(row),
    }


def _by_model(recs):
    """Table order: by model, then by hardware."""
    return sorted(
        recs, key=lambda r: (r.get("model", ""), hardware_label(_hardware(r)))
    )


def _hardware_legend(*rec_lists):
    """One line per hardware on the page, the nightly runner first."""
    keys = {_hardware(r) for recs in rec_lists for r in recs}
    if not keys:
        return ""
    lines = [
        f"- **{hardware_label(k)}**: {HARDWARE.get(k, {}).get('detail', k)}"
        for k in sorted(
            keys,
            key=lambda k: (not HARDWARE.get(k, {}).get("nightly"), hardware_label(k)),
        )
    ]
    return "**Hardware**\n\n" + "\n".join(lines) + "\n\n"


def _llm_model_cell(model, base_url):
    """Render the Model column: the model name linked to its example, then
    (FLM, HF) links to the FastFlowLM source and the HuggingFace page when
    known. HTML so that neither part wraps inside itself."""
    if not model:
        return ""
    model_dir = _MODEL_DIRS.get(model, model)
    name, _, flm = LLM_DISPLAY.get(model, (model, None, None))
    cell = f'<a class="air-nowrap" href="{base_url}llms/{model_dir}/">{name}</a>'
    links = []
    if flm:
        if flm.startswith("https://"):
            url = flm
        else:
            url = _FLM_BLOB + flm if "/" in flm else _FLM_SRC.format(flm)
        links.append(f'<a href="{url}">FLM</a>')
    hf_id = LLM_HF_MODELS.get(model_dir)
    if hf_id:
        links.append(f'<a href="https://huggingface.co/{hf_id}">HF</a>')
    if links:
        cell += f' <span class="air-nowrap">({", ".join(links)})</span>'
    return cell


def _llm_weights(model):
    # Blank rather than a dash: on these tables a dash means "not measured".
    return LLM_DISPLAY.get(model, (None, None, None))[1] or ""


def _ctx_label(n):
    """1024 -> '1k', 131072 -> '128k'."""
    return f"{n // 1024}k" if n and n % 1024 == 0 else str(n)


def load_llm_sweep_history(path):
    """Newest point per (model, context) from sweep_history.ndjson, as curves.

    Same reason as load_llm_history: a snapshot makes publishing destructive, so
    a run that swept nothing would empty the curve table.

    A model keeps only the contexts its latest run swept. A context it no
    longer sweeps would otherwise keep its last number on the table forever.
    """
    if not path or not Path(path).is_file():
        return []
    newest = {}
    verify = {}
    run_ctxs, latest = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        name, ctx = r.get("model"), r.get("context_len")
        if not name or ctx is None:
            continue
        model = (name, _hardware(r))
        ts = r.get("timestamp_utc") or r.get("date") or ""
        run = r.get("run_id")
        if run is not None:
            run_ctxs.setdefault((model, run), set()).add(ctx)
            if model not in latest or ts >= latest[model][0]:
                latest[model] = (ts, run)
        cur = newest.get((model, ctx))
        # A measured point outranks a failed one at the same context, so a bad
        # run leaves the last real number rather than punching a hole.
        better = r.get("decode_tokens_per_sec") is not None
        if cur is None or (better, ts) >= (cur[0], cur[1]):
            newest[(model, ctx)] = (better, ts, r)
        # Verify is a per-model property of the whole run, so it is tracked
        # across the model's rows rather than taken from whichever point won
        # above -- a stale-but-measured point must not drag a stale verify
        # badge along with it. Strictly newest, with no preference for a
        # non-empty value: unlike a throughput number, a correctness badge that
        # silently goes stale is worse than one that is blank, and this table
        # has no per-row date to reveal the staleness. Blank until the next
        # nightly appends the field is the intended transition.
        if model not in verify or ts >= verify[model][0]:
            verify[model] = (ts, r.get("verify_status", ""), _source(r))
    curves = {}
    for (model, ctx), (_, _, r) in sorted(newest.items()):
        live = run_ctxs.get((model, latest[model][1])) if model in latest else None
        if live is not None and ctx not in live:
            continue
        curves.setdefault(
            model,
            {
                "model": model[0],
                "points": [],
                "verify_status": verify[model][1],
                **verify[model][2],
            },
        )["points"].append(
            {
                "context_len": ctx,
                "decode_tokens_per_sec": r.get("decode_tokens_per_sec"),
                "ms_per_token": r.get("ms_per_token"),
                "status": r.get("status", ""),
            }
        )
    return [curves[m] for m in sorted(curves)]


def load_llm_sweeps(sweep_path):
    """Read sweep.json (list of per-model tok/s-vs-context curves), or []."""
    if not sweep_path:
        return []
    p = Path(sweep_path)
    if not p.is_file():
        return []
    try:
        recs = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    # The combined artifact is a list of per-model records. A single per-model
    # <model>.sweep.json is a dict and is an easy thing to point this at by
    # mistake; iterating one yields its keys as strings and blows up further
    # down, so reject the shape here and just drop the table.
    if not isinstance(recs, list):
        print(f"warning: {p} is not a list of sweep records; ignoring it")
        return []
    return [r for r in recs if isinstance(r, dict)]


def _sweep_cell(pt):
    """The point's tok/s, or a marker: ✗ for a failure, — otherwise."""
    tps = pt.get("decode_tokens_per_sec")
    if isinstance(tps, (int, float)):
        return f"{tps:.2f}"
    return "—" if pt.get("status", "") in ("", "ok", "expected_fail") else "✗"


def _swept_models(recs):
    """The models render_llm_sweep will actually put a row on.

    THIS MUST AGREE WITH render_llm_sweep EXACTLY. It is what the scalar table
    uses to decide a model is published below instead, so a model counted here
    but omitted there is dropped from the page altogether -- which is the defect
    the old "did the sweep measure anything" test produced in reverse.

    The one case where a record is not rendered is an axis-less sweep: if no
    point anywhere carries a context_len, render_llm_sweep has no columns to
    build and returns "" for the whole table. Otherwise every record gets a row,
    with a marker per cell it could not fill.
    """
    if not recs:
        return set()
    if not any(pt.get("context_len") for d in recs for pt in d.get("points") or ()):
        return set()
    return {(d.get("model"), _hardware(d)) for d in recs}


def load_llm_accuracy(accuracy_path, tasks_path):
    """Accuracy and task scores per model, for the decode and prefill tables.

    The newest record of each series -- (reference, NPU path, context) from
    accuracy_history.ndjson, the task from tasks_history.ndjson -- whichever
    hardware measured it: the NPU computes the same on every NPU2 machine, so
    a model's accuracy belongs on its row whatever hardware timed that row.
    Each record keeps its own hardware, which its cell's tooltip names.
    """
    newest = {}
    for path, key in (
        (accuracy_path, lambda r: (r["ref_kind"], r["path"], r["ctx"])),
        (tasks_path, lambda r: r["task"]),
    ):
        if not path or not Path(path).is_file():
            continue
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                k = (r["model"], key(r))
            except (json.JSONDecodeError, KeyError):
                continue
            if (r.get("timestamp_utc") or "") >= (
                newest.get(k, {}).get("timestamp_utc") or ""
            ):
                newest[k] = r
    by_model = {}
    for (model, series), r in newest.items():
        by_model.setdefault(model, {})[series] = r
    return by_model


def _same_weights_ref(model):
    """The reference that runs the model's own weights: the bf16 checkpoint
    for a bf16 model, the 4-bit weights dequantized on the CPU otherwise."""
    return "bf16" if (_llm_weights(model) or "bf16") == "bf16" else "dequant"


def _measured_on(r):
    return (
        f"{hardware_label(_hardware(r))}, {(r.get('timestamp_utc') or '')[:10]}, "
        f"mlir-air {(r.get('air_sha') or '')[:7]}"
    )


def _kld_cell(r, more=()):
    """KL divergence, with its error, same top-1 and where it was measured
    in the cell's tooltip. Blank when not measured: a dash in these tables
    marks a context the speed sweep skipped."""
    if r is None:
        return ""
    tip = [
        f"KLD {r['kld_mean']:.4f} ± {r['kld_se']:.4f}",
        f"same top-1 {100 * r['same_top']:.1f}%",
        f"{r['n_tokens']} tokens",
        *more,
        _measured_on(r),
    ]
    return f'<span title="{"; ".join(tip)}">{r["kld_mean"]:.4f}</span>'


def _task_cell(r):
    """% correct on the NPU / on the reference, the paired counts in the
    tooltip."""
    if r is None:
        return ""
    tip = (
        f"{r['n']} questions; right only on the NPU {r['npu_only_right']}, only "
        f"on the reference {r['ref_only_right']}; McNemar p = "
        f"{r['mcnemar_p']:.3f}; {_measured_on(r)}"
    )
    return f'<span title="{tip}">{100 * r["npu"]:.0f}% / {100 * r["ref"]:.0f}%</span>'


def _decode_accuracy(model, acc):
    """The decode table's accuracy cells."""
    same = _same_weights_ref(model)
    head = acc.get((same, "decode", 2048))
    # Longer contexts score the end of one long window; their KLD goes in the
    # tooltip.
    deep = sorted(
        k[2]
        for k in acc
        if isinstance(k, tuple) and k[:2] == (same, "decode") and k[2] != 2048
    )
    extra = [
        (f"{_ctx_label(c)}: KLD {r['kld_mean']:.4f}", r)
        for c in deep
        for r in [acc[(same, "decode", c)]]
    ]
    vs_bf16 = acc.get(("bf16", "decode", 2048))
    if vs_bf16 is not None:
        ratio = math.exp(vs_bf16["ln_ppl_ratio"])
        extra.append((f"PPL vs the bf16 checkpoint {100 * (ratio - 1):+.1f}%", vs_bf16))
    # An entry from another run than the cell's own names where it was measured.
    more = [
        (
            text
            if head is None or _measured_on(r) == _measured_on(head)
            else f"{text} ({_measured_on(r)})"
        )
        for text, r in extra
    ]
    cells = [
        _kld_cell(head, more),
        _task_cell(acc.get("gsm8k")),
        _task_cell(acc.get("mmlu")),
    ]
    return cells


_NO_KLD = (
    "<span title=\"A decision model outputs a choice among the question's "
    'options, not a next-token distribution, so there is no KLD.">n/a</span>'
)


def _prefill_accuracy(model, acc):
    if model in _NO_DECODE_MODELS:
        return [_NO_KLD]
    r = acc.get((_same_weights_ref(model), "prefill", 2048))
    return [_kld_cell(r)]


def _task_counts(accuracy, models):
    """The question counts of the shown models' GSM8K and MMLU scores, for
    the legend: the count when every model ran the same number of questions,
    else their range."""
    parts, varies = [], False
    for task, name in (("gsm8k", "GSM8K"), ("mmlu", "MMLU")):
        ns = sorted(
            {accuracy.get(m, {}).get(task, {}).get("n") for m in models} - {None}
        )
        if ns:
            varies |= len(ns) > 1
            parts.append(
                f"{name} {ns[0]}" if len(ns) == 1 else f"{name} {ns[0]} - {ns[-1]}"
            )
    counts = ", ".join(parts)
    if varies:
        counts += ", by model; each cell's tooltip has its count"
    return counts


def _accuracy_legend(counts):
    return f"""\
**Accuracy** (the decode table's KLD, GSM8K and MMLU; the prefill table's KLD).
The NPU is compared with the same model on the CPU (PyTorch): on wikitext-2 the
way llama.cpp's `llama-perplexity --kl-divergence` does, and on benchmark
questions. Measured offline; the NPU gives the same accuracy on every NPU2
machine. Hover over a number for its details.

- **KLD**: KL divergence of the NPU's next-token distribution from the CPU's
  with the same weights (4-bit weights dequantized on the CPU); 0 means
  identical. It measures the NPU implementation alone. n/a for the decision
  models, which output a choice among a question's options, not a next token.
- **GSM8K / MMLU**: % correct, NPU / original bf16 checkpoint on the CPU, on
  the same questions ({counts}). For 4-bit models this includes the cost of
  the 4-bit weights.
"""


def render_llm_sweep(recs, base_url="", accuracy=None):
    """Render decode tok/s against context length, one row per model, and
    each model's decode accuracy when `accuracy` (load_llm_accuracy) has it.

    Models with a sweep are published here instead of in the single-point table:
    decode throughput is dominated by KV streaming and falls by more than 10x
    across this axis, so one number cannot represent them. Cells without a
    number carry a marker for why (see _sweep_cell), and only the markers that
    actually appear are explained below the table.
    """
    if not recs:
        return ""

    ctxs = sorted(
        {
            pt.get("context_len")
            for d in recs
            for pt in d.get("points", []) or []
            if pt.get("context_len")
        }
    )
    if not ctxs:
        return ""

    acc_head = ["KLD", "GSM8K", "MMLU"] if accuracy else []
    head = (
        "| Model | Hardware | Weights | "
        + " | ".join([_ctx_label(c) for c in ctxs] + acc_head)
        + " | Verify |"
    )
    sep = (
        "|:------|:---------|:--------|"
        + "".join("------:|" for _ in ctxs + acc_head)
        + ":------:|"
    )

    rows, markers, models = [], set(), []
    for d in _by_model(recs):
        models.append(d.get("model"))
        acc_cells = []
        if accuracy:
            acc_cells = _decode_accuracy(
                d.get("model", ""), accuracy.get(d.get("model"), {})
            )
        by_ctx = {pt.get("context_len"): pt for pt in d.get("points", []) or []}
        cells = []
        for c in ctxs:
            cell = _sweep_cell(by_ctx.get(c) or {})
            if cell in ("—", "✗"):
                markers.add(cell)
            cells.append(cell)
        verify = _VERIFY_CELL.get(d.get("verify_status", ""), "")
        rows.append(
            f'| {_llm_model_cell(d.get("model", ""), base_url)} '
            f"| {hardware_label(_hardware(d))} "
            f'| {_llm_weights(d.get("model", ""))} | '
            + " | ".join(cells + acc_cells)
            + f" | {verify} |"
        )

    # Only explain the markers that are actually on the table. A legend for a
    # symbol no cell uses reads as a caveat about the numbers above it.
    legend = "\n\n".join(
        note
        for marker, note in (
            # Both meanings, because a dash carries both and the reader cannot
            # tell them apart from the cell. Models no longer share one context
            # list -- a host-attention design's KV cache is numpy, so its list
            # stops where the box stops holding it -- and this used to claim
            # every dash was a failure.
            ("—", "— not swept at this context, or an expected failure."),
            ("✗", "✗ unexpected failure."),
        )
        if marker in markers
    )

    return f"""

### Decode throughput vs context (tok/s)

Steady-state decode throughput at increasing KV-cache depth.

{head}
{sep}
{chr(10).join(rows)}

{legend}

{_accuracy_legend(_task_counts(accuracy, models)) if accuracy else ""}"""


def load_llm_prefill_sweep_history(path):
    """Newest point per (model, prefill length) from the TTFT series.

    Same merge semantics as load_llm_sweep_history -- a run that swept nothing
    must not empty the table -- against the prefill_len axis instead.

    A model keeps only the lengths its latest run swept. Models do not share one
    list of lengths here, and a length a model no longer sweeps would otherwise
    keep its last number on the table forever.
    """
    if not path or not Path(path).is_file():
        return []
    newest, verify = {}, {}
    run_lens, latest = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        name, plen = r.get("model"), r.get("prefill_len")
        if not name or plen is None:
            continue
        model = (name, _hardware(r))
        ts = r.get("timestamp_utc") or r.get("date") or ""
        run = r.get("run_id")
        if run is not None:
            run_lens.setdefault((model, run), set()).add(plen)
            if model not in latest or ts >= latest[model][0]:
                latest[model] = (ts, run)
        cur = newest.get((model, plen))
        better = r.get("ttft_ms") is not None
        if cur is None or (better, ts) >= (cur[0], cur[1]):
            newest[(model, plen)] = (better, ts, r)
        if model not in verify or ts >= verify[model][0]:
            verify[model] = (ts, r.get("verify_status", ""), _source(r))
    curves = {}
    for (model, plen), (_, _, r) in sorted(newest.items()):
        live = run_lens.get((model, latest[model][1])) if model in latest else None
        if live is not None and plen not in live:
            continue
        curves.setdefault(
            model,
            {
                "model": model[0],
                "points": [],
                "verify_status": verify[model][1],
                **verify[model][2],
            },
        )["points"].append(
            {
                "prefill_len": plen,
                "ttft_ms": r.get("ttft_ms"),
                "status": r.get("status", ""),
            }
        )
    return [curves[m] for m in sorted(curves)]


def _prefill_sweep_cell(pt):
    """The point's TTFT in ms, or a marker: ✗ for a failure, — otherwise."""
    ttft = pt.get("ttft_ms")
    if isinstance(ttft, (int, float)):
        return f"{ttft:.0f}"
    return "—" if pt.get("status", "") in ("", "ok", "expected_fail") else "✗"


def render_llm_prefill_sweep(recs, base_url="", accuracy=None):
    """Render prefill TTFT against prefill length, one row per model, and
    each model's prefill KLD when `accuracy` (load_llm_accuracy) has it.

    The x-axis is the number of token rows the prefill computes, which is what
    TTFT scales with. A fused prefill is timed on a prompt of that many tokens,
    one build serving every length. A per-op prefill pads the prompt to the
    length its ELFs were built for and reads the last real token's row, so for
    it the column is the built length and each column a separate build (at a
    fixed engine a 128-token prompt and a 2048-token one cost the same).
    """
    if not recs:
        return ""

    lens = sorted(
        {
            pt.get("prefill_len")
            for d in recs
            for pt in d.get("points", []) or []
            if pt.get("prefill_len")
        }
    )
    if not lens:
        return ""

    acc_head = ["KLD"] if accuracy else []
    head = (
        "| Model | Hardware | Weights | "
        + " | ".join([_ctx_label(l) for l in lens] + acc_head)
        + " | Verify |"
    )
    sep = (
        "|:------|:---------|:--------|"
        + "".join("------:|" for _ in lens + acc_head)
        + ":------:|"
    )

    rows, markers = [], set()
    for d in _by_model(recs):
        acc_cells = []
        if accuracy:
            acc_cells = _prefill_accuracy(
                d.get("model", ""), accuracy.get(d.get("model"), {})
            )
        by_len = {pt.get("prefill_len"): pt for pt in d.get("points", []) or []}
        cells = []
        for l in lens:
            cell = _prefill_sweep_cell(by_len.get(l) or {})
            if cell in ("—", "✗"):
                markers.add(cell)
            cells.append(cell)
        verify = _VERIFY_CELL.get(d.get("verify_status", ""), "")
        rows.append(
            f'| {_llm_model_cell(d.get("model", ""), base_url)} '
            f"| {hardware_label(_hardware(d))} "
            f'| {_llm_weights(d.get("model", ""))} | '
            + " | ".join(cells + acc_cells)
            + f" | {verify} |"
        )

    legend = "\n\n".join(
        note
        for marker, note in (
            # Both cases that produce a dash: a length this model was not swept
            # at (no point at all), and one listed in --expect-fail, which
            # sweep_prefill.py publishes as status "expected_fail" with the real
            # cause in `detail`. Anything else that failed is ✗.
            ("—", "— not swept at this length, or an expected failure."),
            ("✗", "✗ unexpected failure."),
        )
        if marker in markers
    )

    return f"""

### Prefill latency vs prefill length (TTFT, ms)

Time to first token at increasing prefill length. A model with a fused prefill
is timed on a prompt of exactly that many tokens, one build serving every
length. A per-op prefill pads the prompt to the length its ELFs were built for,
so each of its columns is a separate build and TTFT tracks that length rather
than the number of real prompt tokens.

{head}
{sep}
{chr(10).join(rows)}

{legend}
"""


def load_llm_image_sweep_history(path):
    """Newest point per (model, image-token budget) from the image-turn series,
    with load_llm_prefill_sweep_history's semantics on the image_budget axis.

    Each record's timestamp_utc is that of its newest point with a TTFT, so the
    Measured date matches the numbers shown; verify_utc is that of the series'
    newest row, which its verify_status comes from."""
    if not path or not Path(path).is_file():
        return []
    newest, verify = {}, {}
    run_budgets, latest = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        name, budget = r.get("model"), r.get("image_budget")
        if not name or budget is None:
            continue
        model = (name, _hardware(r))
        ts = r.get("timestamp_utc") or r.get("date") or ""
        run = r.get("run_id")
        if run is not None:
            run_budgets.setdefault((model, run), set()).add(budget)
            if model not in latest or ts >= latest[model][0]:
                latest[model] = (ts, run)
        cur = newest.get((model, budget))
        better = r.get("ttft_ms") is not None
        if cur is None or (better, ts) >= (cur[0], cur[1]):
            newest[(model, budget)] = (better, ts, r)
        if model not in verify or ts >= verify[model][0]:
            verify[model] = (ts, r.get("verify_status", ""), _source(r))
    curves = {}
    for (model, budget), (_, ts, r) in sorted(newest.items()):
        live = run_budgets.get((model, latest[model][1])) if model in latest else None
        if live is not None and budget not in live:
            continue
        d = curves.setdefault(
            model,
            {
                "model": model[0],
                "points": [],
                "verify_status": verify[model][1],
                "verify_utc": verify[model][0],
                "timestamp_utc": "",
                **verify[model][2],
            },
        )
        if r.get("ttft_ms") is not None:
            d["timestamp_utc"] = max(d["timestamp_utc"], ts)
        d["points"].append(
            {
                k: r.get(k)
                for k in (
                    "image_budget",
                    "image_tokens",
                    "ttft_ms",
                    "decode_tokens_per_sec",
                    "status",
                )
            }
        )
    return [curves[m] for m in sorted(curves)]


def _image_models(recs):
    """(model, hardware) of every row render_llm_image_sweep puts on the page."""
    return frozenset(
        (d.get("model"), _hardware(d))
        for d in recs
        if any(pt.get("image_budget") for pt in d.get("points", []) or [])
    )


def render_llm_image_sweep(recs, base_url="", verify=None):
    """Image-turn TTFT against the image-token budget, one row per model.

    TTFT here is the vision encoder plus the prefill of a short prompt around
    one image, so it is not comparable with the prefill table's TTFT at the
    same number of tokens. Decode after the image is the text decoder's, so it
    is one column, the range over the budgets, rather than a curve.

    `verify` maps (model, hardware) to the (timestamp, verify_status) of that
    model's newest perf-history row. A run that fails verify writes no image
    sweep, so that row is the newer word on it when it postdates the sweep.

    HTML rather than a markdown table, for the header row that spans the
    budget columns.
    """
    if not _image_models(recs):
        return ""
    budgets = sorted(
        {
            pt["image_budget"]
            for d in recs
            for pt in d.get("points", []) or []
            if pt.get("image_budget")
        }
    )
    verify = verify or {}
    td_l, td_r = '<td style="text-align: left;">', '<td style="text-align: right;">'
    td_c = '<td style="text-align: center;">'
    rows, markers = [], set()
    for d in _by_model(recs):
        key = (d.get("model"), _hardware(d))
        status = d.get("verify_status", "")
        if key in verify and verify[key][0] > (d.get("verify_utc") or ""):
            status = verify[key][1]
        pts = d.get("points", []) or []
        by_budget = {pt.get("image_budget"): pt for pt in pts}
        cells = []
        for b in budgets:
            cell = _prefill_sweep_cell(by_budget.get(b) or {})
            if cell in ("—", "✗"):
                markers.add(cell)
            cells.append(f"{td_r}{cell}</td>")
        tok_s = sorted(
            pt["decode_tokens_per_sec"]
            for pt in pts
            if isinstance(pt.get("decode_tokens_per_sec"), (int, float))
        )
        if not tok_s:
            decode = "—"
        elif f"{tok_s[0]:.1f}" == f"{tok_s[-1]:.1f}":
            decode = f"{tok_s[0]:.1f}"
        else:
            decode = f"{tok_s[0]:.1f}–{tok_s[-1]:.1f}"
        rows.append(
            "<tr>"
            f'{td_l}{_llm_model_cell(d.get("model", ""), base_url)}</td>'
            f"{td_l}{hardware_label(_hardware(d))}</td>"
            f'{td_l}{_llm_weights(d.get("model", ""))}</td>'
            + "".join(cells)
            + f"{td_r}{decode}</td>"
            f'{td_l}{(d.get("timestamp_utc") or "")[:10] or "—"}</td>'
            f'{td_c}{_VERIFY_CELL.get(status, "")}</td>'
            "</tr>"
        )
    th = (
        '<th style="text-align: {}; vertical-align: bottom;" rowspan="2">{}</th>'.format
    )
    head = (
        "<tr>"
        + th("left", "Model")
        + th("left", "Hardware")
        + th("left", "Weights")
        + f'<th style="text-align: center;" colspan="{len(budgets)}">'
        "Number of image tokens</th>"
        + th("right", "Decode (tok/s)")
        + th("left", "Measured")
        + th("center", "Verify")
        + "</tr>\n<tr>"
        + "".join(f'<th style="text-align: right;">{b}</th>' for b in budgets)
        + "</tr>"
    )
    legend = "\n\n".join(
        note
        for marker, note in (
            ("—", "— not measured at this budget."),
            ("✗", "✗ failed."),
        )
        if marker in markers
    )
    return f"""

### Image + text: time to first token vs image tokens (ms)

One image and the prompt "Describe this image.". Each budget column is the
number of image tokens the image may take; the cell is the time to first token,
which is the vision encoder plus the prefill. **Decode** is generation after the
image, the range over the budgets.

<table>
<thead>{head}</thead>
<tbody>
{chr(10).join(rows)}
</tbody>
</table>

{legend}
"""


def load_llm_history(path):
    """Newest row per model and hardware from the append-only history, in
    perf.json shape.

    The table is a MERGE, not a snapshot. Rendering it from one run's perf.json
    made every publish destructive: a run that measured nothing replaced the
    whole table with nothing. Keyed per model, a run simply contributes the
    models it measured and leaves the rest at their last known value, dated.
    """
    if not path or not Path(path).is_file():
        return []
    newest, measured = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("model"):
            continue
        model = (r["model"], _hardware(r))
        ts = r.get("timestamp_utc") or r.get("date") or ""
        if model not in newest or ts >= newest[model][0]:
            newest[model] = (ts, r)
        # A row with no metrics records that a run failed; it should not erase
        # the last numbers we have. Prefer the newest row that measured
        # something -- its older Measured date is the staleness signal.
        if r.get("decode_tokens_per_sec") is not None or r.get("ttft_ms") is not None:
            if model not in measured or ts >= measured[model][0]:
                measured[model] = (ts, r)
    newest.update(measured)
    return [
        {
            "model": model[0],
            "timestamp_utc": r.get("timestamp_utc"),
            **_source(r),
            "verify_status": r.get("verify_status", ""),
            "metrics": {
                "ttft_ms": r.get("ttft_ms"),
                "decode_tokens_per_sec": r.get("decode_tokens_per_sec"),
                "context_len": r.get("context_len"),
                "real_time_factor": r.get("real_time_factor"),
            },
            "toolchain": {
                "mlir_air_sha": r.get("air_sha", ""),
                "mlir_aie_hash": r.get("aie_hash", ""),
                "llvm_aie_version": r.get("peano", ""),
            },
        }
        for model, (_, r) in sorted(newest.items())
    ]


def config_prefill_curves(recs, prefill_sweep_recs=()):
    """Prefill curves of the models profiled once per native configuration
    (_CONFIG_PREFILL). Each configuration builds its prefill for its own P, so
    its TTFT is the point at that length, as a per-op prefill's column is in
    render_llm_prefill_sweep. A model that has a measured prefill sweep on the
    same hardware keeps it."""
    have = {(d.get("model"), _hardware(d)) for d in prefill_sweep_recs}
    rank = {"": 0, "pass": 1, "skip": 2, "fail": 3}
    curves = {}
    for d in recs:
        cfg = _CONFIG_PREFILL.get(d.get("model"))
        if cfg is None:
            continue
        module, plen = cfg
        key = (module, _hardware(d))
        if key in have:
            continue
        c = curves.setdefault(
            key,
            {
                "model": module,
                "points": [],
                "verify_status": "",
                **{k: d[k] for k in ("source", "hardware") if k in d},
            },
        )
        ttft = (d.get("metrics") or {}).get("ttft_ms")
        c["points"].append(
            {
                "prefill_len": plen,
                "ttft_ms": ttft,
                "status": "ok" if ttft is not None else "fail",
            }
        )
        # the worst configuration: a failure, then a skipped gate, then a pass
        v = d.get("verify_status", "")
        if rank.get(v, 0) > rank.get(c["verify_status"], 0):
            c["verify_status"] = v
    for c in curves.values():
        c["points"].sort(key=lambda pt: pt["prefill_len"])
    return [curves[k] for k in sorted(curves)]


def _prefill_swept_models(recs):
    """The models render_llm_prefill_sweep will actually put a row on.

    MUST AGREE WITH render_llm_prefill_sweep, for the same reason
    _swept_models must agree with render_llm_sweep: the scalar table consults
    it to decide a metric is published below instead.
    """
    if not recs:
        return frozenset()
    if not any(pt.get("prefill_len") for d in recs for pt in d.get("points", []) or []):
        return frozenset()
    return frozenset((d.get("model", ""), _hardware(d)) for d in recs)


def load_spec_decode_history(path):
    """Newest study per model from spec_decode_history.ndjson, in full20.json
    shape (overall + per_dataset), so a night whose study did not finish keeps
    the previous one on the page."""
    if not path or not Path(path).is_file():
        return []
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("model") and r.get("dataset"):
            rows.setdefault((r["model"], _hardware(r)), []).append(r)
    studies = []
    for model in sorted(rows):
        newest = max(r.get("timestamp_utc") or "" for r in rows[model])
        run = [r for r in rows[model] if (r.get("timestamp_utc") or "") == newest]
        first = run[0]
        metrics = {
            r["dataset"]: {
                "b1_tokens_per_second": r.get("target_tokens_per_sec"),
                "dflash_tokens_per_second": r.get("spec_tokens_per_sec"),
                "speedup": r.get("speedup"),
                "emitted_per_round": r.get("emitted_per_round"),
                "acceptance_rate": r.get("acceptance_rate"),
            }
            for r in run
        }
        studies.append(
            {
                "model": model[0],
                "timestamp_utc": newest,
                "verify_status": first.get("verify_status", ""),
                **_source(first),
                "samples_per_dataset": first.get("samples_per_dataset"),
                "requests_per_engine": first.get("requests_per_engine"),
                "max_new_tokens": first.get("max_new_tokens"),
                "prompt_tokens": {
                    "min": first.get("prompt_tokens_min"),
                    "max": first.get("prompt_tokens_max"),
                },
                "overall": metrics.pop(SPEC_ALL, {}),
                "per_dataset": metrics,
            }
        )
    return studies


def load_spec_decode(path):
    """Read a nightly full20.json (list of paired studies), or []."""
    if not path or not Path(path).is_file():
        return []
    try:
        recs = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return [r for r in recs if isinstance(r, dict)] if isinstance(recs, list) else []


# Dataset key of the all-requests row in spec_decode_history.ndjson.
SPEC_ALL = "all"

# The draft model each speculative-decoding record pairs with its target, and
# the number of tokens the target verifies per pass.
_SPEC_DRAFTS = {
    "qwen3_4b_dflash_b8": ("z-lab/Qwen3-4B-DFlash-b16", 8),
    "qwen3_4b_dflash_b16": ("z-lab/Qwen3-4B-DFlash-b16", 16),
    "qwen3_4b_dflare_b8": ("AngelSlim/Qwen3-4b-dflare", 8),
    "qwen3_4b_dflare_b16": ("AngelSlim/Qwen3-4b-dflare", 16),
    "qwen3_8b_dflash_b8": ("z-lab/Qwen3-8B-DFlash-b16", 8),
    "qwen3_8b_dflash_b16": ("z-lab/Qwen3-8B-DFlash-b16", 16),
    "qwen3_8b_dflare_b8": ("AngelSlim/Qwen3-8b-dflare", 8),
    "qwen3_8b_dflare_b16": ("AngelSlim/Qwen3-8b-dflare", 16),
    "llama31_8b_dflash_b8": ("z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat", 8),
    "llama31_8b_dflash_b16": ("z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat", 16),
    "gemma4_bolt_e4b_dflash_b8": ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash", 8),
    "qwen3_coder_30b_a3b_dflash_b8": ("z-lab/Qwen3-Coder-30B-A3B-DFlash", 8),
    "gpt_oss_20b_dflash_b8": ("z-lab/gpt-oss-20b-DFlash", 8),
    "gpt_oss_20b_dflare_b8": ("AngelSlim/Gpt-oss-20b-dflare", 8),
}


def _num(v, fmt):
    return "—" if v is None else format(v, fmt)


def render_spec_decode(studies, base_url=""):
    """The speculative-decoding section, or "" with no study to show.

    One row per dataset plus the total, so a speedup that varies by workload is
    not hidden behind a single number. HTML rather than a markdown table: the
    model and its verify result span all of a study's rows.
    """
    studies = [d for d in studies if d.get("per_dataset") or d.get("overall")]
    if not studies:
        return ""
    studies.sort(
        key=lambda d: (
            LLM_DISPLAY.get(d.get("model"), (d.get("model", ""),))[0],
            _SPEC_DRAFTS.get(d.get("model"), (None, 0))[1],
            hardware_label(_hardware(d)),
        )
    )
    td_l, td_r = '<td style="text-align: left;">', '<td style="text-align: right;">'

    def cells(name, m):
        return (
            f"{td_l}{name}</td>"
            f'{td_r}{_num(m.get("b1_tokens_per_second"), ".2f")}</td>'
            f'{td_r}{_num(m.get("dflash_tokens_per_second"), ".2f")}</td>'
            f'{td_r}{_num(m.get("speedup"), ".2f")}×</td>'
            f'{td_r}{_num(m.get("emitted_per_round"), ".2f")}</td>'
            f'{td_r}{_num(m.get("acceptance_rate"), ".2f")}</td>'
        )

    body = []
    for d in studies:
        per = d.get("per_dataset") or {}
        names = list(per) + [f"<strong>all {d.get('requests_per_engine', '')}</strong>"]
        metrics = list(per.values()) + [d.get("overall") or {}]
        span = len(names)
        model = _llm_model_cell(d.get("model", ""), base_url)
        draft, block = _SPEC_DRAFTS.get(d.get("model"), (None, None))
        if draft:
            model += (
                f'<br>draft: <a href="https://huggingface.co/{draft}">'
                f'{draft.split("/")[-1]}</a>, block {block}'
            )
        verify = _VERIFY_CELL.get(d.get("verify_status", ""), "")
        for i, (name, m) in enumerate(zip(names, metrics)):
            lead = tail = ""
            if i == 0:
                lead = (
                    f'<td style="text-align: left; vertical-align: middle;" '
                    f'rowspan="{span}">{model}</td>'
                    f'<td style="text-align: left; vertical-align: middle;" '
                    f'rowspan="{span}">{hardware_label(_hardware(d))}</td>'
                )
                tail = (
                    f'<td style="text-align: center; vertical-align: middle;" '
                    f'rowspan="{span}">{verify}</td>'
                )
            body.append(f"<tr>{lead}{cells(name, m)}{tail}</tr>")

    d = studies[0]
    pts = [x.get("prompt_tokens") or {} for x in studies]
    lo = [p["min"] for p in pts if p.get("min") is not None]
    hi = [p["max"] for p in pts if p.get("max") is not None]
    prompts = f" Prompts are {min(lo)}–{max(hi)} tokens." if lo and hi else ""
    datasets = ", ".join(d.get("per_dataset") or {})
    th = '<th style="text-align: {};">{}</th>'.format
    head = "".join(
        [th("left", "Model"), th("left", "Hardware"), th("left", "Dataset")]
        + [
            th("right", h)
            for h in (
                "Target only (tok/s)",
                "Speculative (tok/s)",
                "Speedup",
                "Tokens / pass",
                "Acceptance",
            )
        ]
        + [th("center", "Verify")]
    )
    return f"""
### Speculative decoding

A draft model proposes a block of tokens and the target model verifies the block in one pass. **Target only** is the same target model decoding one token per pass. Both decode the same {d.get("requests_per_engine")} prompts, {d.get("samples_per_dataset")} from each of {datasets}, greedy, up to {d.get("max_new_tokens")} new tokens, prefill excluded.{prompts} Throughput is each engine's total generated tokens divided by its total decode time over the requests in the row. The two engines use different matrix arithmetic (single-token GEMV vs batched verification), so their greedy outputs diverge and the generated token counts differ.

<table>
<thead><tr>{head}</tr></thead>
<tbody>
{chr(10).join(body)}
</tbody>
</table>

"""


def render_vla_benchmark(recs, base_url=""):
    """The VLA section, or "" when no VLA model has a row.

    Its own table because the column meanings differ, not just the numbers. A
    policy emits one action chunk: the latency to that chunk is what `ttft_ms`
    carries for these models (extract_perf.py reads it off an "Action chunk"
    line), and `context_len` is the prefix the backbone attends over, not a KV
    depth that could be swept. Naming those columns what they are is the point
    of splitting -- rendering them under "TTFT" and "Context" next to nine
    autoregressive models invites reading a chunk latency as a prefill latency.
    """
    rows = [d for d in recs if d.get("model") in _VLA_MODELS]
    if not rows:
        return ""
    body = "\n".join(
        f'| {_llm_model_cell(d.get("model", ""), base_url)} '
        f"| {hardware_label(_hardware(d))} "
        f'| {"—" if (m := d.get("metrics", {})).get("context_len") is None else m["context_len"]} '
        f'| {"—" if m.get("ttft_ms") is None else m["ttft_ms"]} '
        f'| {(d.get("timestamp_utc") or "")[:10] or "—"} '
        f'| {_VERIFY_CELL.get(d.get("verify_status", ""), "")} |'
        for d in _by_model(rows)
    )
    return f"""\
### Vision-Language-Action policies

Not autoregressive: these emit one action chunk per observation rather than a
token stream, so there is no decode throughput and no context to sweep.
**Action chunk** is the latency to the model's first usable output.
**Prefix** is the token count the backbone attends over.

| Model | Hardware | Prefix | Action chunk (ms) | Measured | Verify |
|:------|:---------|-------:|------------------:|:---------|:------:|
{body}

"""


def render_speech_benchmark(recs, base_url=""):
    """The speech-to-text section, or "" when no speech model has a row.

    TTFT is from the audio to the first token: the log-mel, the encoder over
    the audio window and the decoder's prompt. The real-time factor is the
    whole transcription's time over the audio's duration.
    """
    rows = [d for d in recs if d.get("model") in _SPEECH_MODELS]
    if not rows:
        return ""

    def cell(v):
        return "—" if v is None else v

    body = "\n".join(
        f'| {_llm_model_cell(d.get("model", ""), base_url)} '
        f"| {hardware_label(_hardware(d))} "
        f'| {cell((m := d.get("metrics", {})).get("ttft_ms"))} '
        f'| {cell(m.get("decode_tokens_per_sec"))} '
        f'| {cell(m.get("real_time_factor"))} '
        f'| {(d.get("timestamp_utc") or "")[:10] or "—"} '
        f'| {_VERIFY_CELL.get(d.get("verify_status", ""), "")} |'
        for d in _by_model(rows)
    )
    return f"""\
### Speech-to-text

Each request transcribes one audio clip of at most 30 s. **TTFT** is from the
audio to the first token; **Decode** is the generation throughput after it;
**Real-time factor** is the request's time over the audio's duration (lower is
faster).

| Model | Hardware | TTFT (ms) | Decode (tok/s) | Real-time factor | Measured | Verify |
|:------|:---------|----------:|---------------:|-----------------:|:---------|:------:|
{body}

"""


def render_llm_benchmark(
    perf_path,
    base_url="",
    perf_history_link="perf-history.html",
    sweep_recs=(),
    prefill_sweep_recs=(),
    history_path=None,
    spec_decode_recs=(),
    accuracy=None,
    image_sweep_recs=(),
):
    """Render the nightly LLM benchmark section.

    Prefers the append-only history (newest row per model) over a single run's
    perf.json, so publishing cannot delete a model the latest run did not
    measure. perf.json is the fallback for the first run and for local use.
    """
    recs = load_llm_history(history_path)
    if not recs and perf_path and Path(perf_path).is_file():
        try:
            recs = json.loads(Path(perf_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            recs = []
    recs = _published(recs)
    sweep_recs = _published(sweep_recs)
    prefill_sweep_recs = _published(prefill_sweep_recs)
    image_sweep_recs = _published(image_sweep_recs)
    if not recs:
        return ""

    prefill_sweep_recs = list(prefill_sweep_recs) + config_prefill_curves(
        recs, prefill_sweep_recs
    )

    def _fmt(v, digits=None):
        if v is None:
            return "—"
        return round(v, digits) if digits is not None and isinstance(v, float) else v

    # Models with a sweep are published in the sweep table below instead; a
    # single near-zero-context point next to a curve invites reading the two as
    # comparable numbers, and they are not.
    #
    # PARTICIPATING in the sweep displaces the scalar row -- not measuring
    # something in it. This used to require a non-null tok/s, to stop a model
    # whose every context failed from appearing in neither table. That guard is
    # obsolete: render_llm_sweep emits a row for every record it is given, with
    # a marker per failed cell, so such a model does appear. What the guard
    # actually produced was the opposite problem -- gemma4_e2b_q4nx, whose every
    # context was then an expected failure under #1984, was listed THREE times: once
    # here with a null decode, once in the sweep table, and once in the prefill
    # sweep table.
    #
    # Keyed on the decode sweep alone, deliberately. The prefill-sweep models are
    # a subset of the decode-sweep ones, so this covers them; keying on either
    # would risk dropping a model that is only in the prefill sweep, taking its
    # decode number off the page entirely.
    swept = _swept_models(sweep_recs)

    # A row is displaced by CURVES, per metric -- not by participating in one
    # sweep. A model in the decode sweep with no prefill sweep still needs its
    # TTFT published somewhere, and this table is the only somewhere there is.
    # Keying the whole row on the decode sweep alone deleted the TTFT of nine
    # models the moment they were swept, which is the mirror image of the
    # failure the comment above warns about.
    prefill_swept = _prefill_swept_models(prefill_sweep_recs)

    # A speculative-decoding record's profile row is one short prompt; its own
    # section reports the paired study instead.
    spec = {
        (d.get("model"), _hardware(d)) for d in spec_decode_recs if d.get("per_dataset")
    }

    # An image-input model's TTFT includes its vision encoder; its own table
    # below carries both metrics.
    image = _image_models(image_sweep_recs)

    rows = []
    for d in _by_model(recs):
        # A VLA model is published in its own table below; two of these three
        # columns do not apply to it. See _VLA_MODELS.
        name = d.get("model")
        key = (name, _hardware(d))
        if name in _VLA_MODELS or name in _SPEECH_MODELS or key in spec or key in image:
            continue
        # A per-configuration row's metrics are on its module's curves.
        curve_key = (_CONFIG_PREFILL.get(name, (name,))[0], _hardware(d))
        in_decode, in_prefill = curve_key in swept, curve_key in prefill_swept
        if in_prefill and (in_decode or name in _NO_DECODE_MODELS):
            continue
        m = d.get("metrics", {})
        verify = _VERIFY_CELL.get(d.get("verify_status", ""), "")
        # Blank whichever metric a curve below already carries, so the reader is
        # never invited to compare a single near-zero-context point against that
        # model's own curve.
        rows.append(
            f'| {_llm_model_cell(name or "", base_url)} '
            f"| {hardware_label(_hardware(d))} "
            f'| {_fmt(m.get("context_len"))} '
            f'| {"↓" if in_prefill else _fmt(m.get("ttft_ms"), 1)} '
            f'| {"↓" if in_decode else _fmt(m.get("decode_tokens_per_sec"), 2)} '
            f'| {(d.get("timestamp_utc") or "")[:10] or "—"} '
            f"| {verify} |"
        )

    # Provenance describes the NEWEST nightly row; rows carry their own Measured
    # date because a merged table can hold models from different runs, and
    # each row names its hardware.
    nightly = [r for r in recs if r.get("source") != "offline"] or recs
    prov = max(
        (r for r in nightly if (r.get("toolchain") or {}).get("mlir_air_sha")),
        key=lambda r: r.get("timestamp_utc") or "",
        default=nightly[0],
    )
    tc = prov.get("toolchain", {})
    date = max((r.get("timestamp_utc") or "" for r in nightly), default="")[:10]
    air = (tc.get("mlir_air_sha") or "")[:7]
    aie = (tc.get("mlir_aie_hash") or "")[:7]
    peano = tc.get("llvm_aie_version") or ""
    provenance = " · ".join(
        s
        for s in [
            f"Last updated {date}" if date else "",
            f"mlir-air {air}" if air else "",
            f"mlir-aie {aie}" if aie else "",
            f"llvm-aie {peano}" if peano else "",
        ]
        if s
    )

    _sweep_table = render_llm_sweep(sweep_recs, base_url=base_url, accuracy=accuracy)
    _prefill_table = render_llm_prefill_sweep(
        prefill_sweep_recs, base_url=base_url, accuracy=accuracy
    )
    _image_table = render_llm_image_sweep(
        image_sweep_recs,
        base_url=base_url,
        verify={
            (d.get("model"), _hardware(d)): (
                d.get("timestamp_utc") or "",
                d.get("verify_status", ""),
            )
            for d in recs
        },
    )
    _spec_table = render_spec_decode(spec_decode_recs, base_url=base_url)
    _vla_table = render_vla_benchmark(recs, base_url=base_url)
    _speech_table = render_speech_benchmark(recs, base_url=base_url)

    # The single-point table is for models that have no curve yet. Once every
    # model is swept it has no rows, and a header with an empty body renders as
    # a broken table rather than as nothing -- so it is omitted entirely. This
    # is the expected steady state, not an error: the curves below carry the
    # same models at every context instead of at one.
    _scalar_table = (
        f"""\
Single-point rows — metrics that do not yet have a curve below. ↓ means that
model's number for this metric is in a curve instead.

| Model | Hardware | Context | TTFT (ms) | Decode (tok/s) | Measured | Verify |
|:------|:---------|--------:|----------:|---------------:|:---------|:------:|
{chr(10).join(rows)}

"""
        if rows
        else ""
    )
    return f"""\

## Nightly LLM Benchmark (NPU2)

End-to-end LLM inference performance on NPU2. Each row names the hardware it was measured on: the benchmark runner's rows are refreshed nightly, rows from other machines are measured offline. **TTFT** is time to first token (prefill latency); **Decode** is steady-state generation throughput.

{_hardware_legend(recs, sweep_recs, prefill_sweep_recs, image_sweep_recs, spec_decode_recs)}{_VERIFY_LEGEND}

{_scalar_table}{_sweep_table}
{_prefill_table}{_image_table}
{_spec_table}{_vla_table}{_speech_table}\U0001f4c8 [Performance history over time]({perf_history_link}) — per-nightly TTFT and decode throughput plotted per model.

_{provenance}_

"""


def _operator_dashboard(base_url=""):
    """The operator dashboard table + status legend (no LLM section)."""
    table_body = "\n".join(generate_dashboard_table(base_url=base_url))
    return f"""\
<!-- This file is auto-generated by generate_readme.py. Do not edit manually. -->

# MLIR-AIR Programming Examples

These programming examples demonstrate how to leverage the AIR design flow with mlir-air Python bindings and the mlir-air intermediate representation (IR) to build applications targeting AI Engines on AMD NPUs.

## Operator Dashboard

| Category | Operation | Datatype(s) | NPU1 | NPU2 | Design Example |
|:---------|:----------|:------------|:----:|:----:|:---------------|
{table_body}

### Status Legend

- \U0001f7e2 Supported and tested
- \U0001f7e1 Work in progress
- \u26aa Not yet supported

**NPU1** = AMD Ryzen AI (Phoenix, AIE2) &nbsp;&nbsp; **NPU2** = AMD Ryzen AI (Strix, AIE2P)
"""


def _getting_started_footer():
    return """\
## Getting Started

See the top-level [README](../README.md) for environment setup and build instructions. Once your environment is configured:

```bash
# Example: run matrix multiplication (bf16, 4x4 herd, 512x512x512)
cd matrix_multiplication/bf16
make run4x4

# Print generated MLIR without running
make print
```

Most examples with a `Makefile` support `make run` (compile and execute on hardware) and `make print` (generate MLIR only). Examples without a Makefile can be run directly with Python:

```bash
python3 run.py                    # compile and run (XRTRunner)
python3 run.py --print-module-only  # print IR only
```
"""


def generate_readme(
    base_url="",
    llm_perf_path=None,
    section="full",
    llm_sweep_path=None,
    llm_history_path=None,
    llm_sweep_history_path=None,
    llm_prefill_sweep_path=None,
    llm_prefill_sweep_history_path=None,
    llm_spec_decode_path=None,
    llm_spec_decode_history_path=None,
    llm_accuracy_history_path=None,
    llm_tasks_history_path=None,
    llm_image_sweep_path=None,
    llm_image_sweep_history_path=None,
):
    """Generate dashboard content.

    section:
      - "full"      : operator dashboard + LLM benchmark + getting-started (legacy).
      - "operators" : operator dashboard + status legend only (MkDocs Programming
                      Examples page).
      - "llm"       : a standalone "LLMs on NPU" page \u2014 intro + the live nightly
                      benchmark table (MkDocs LLMs overview). The benchmark's
                      Performance History link targets the sibling MkDocs page.
    """
    if section == "operators":
        return _operator_dashboard(base_url=base_url)

    spec_decode_recs = load_spec_decode_history(
        llm_spec_decode_history_path
    ) or load_spec_decode(llm_spec_decode_path)
    accuracy = load_llm_accuracy(llm_accuracy_history_path, llm_tasks_history_path)
    image_sweep_recs = load_llm_image_sweep_history(
        llm_image_sweep_history_path
    ) or load_llm_sweeps(llm_image_sweep_path)

    if section == "llm":
        llm_section = render_llm_benchmark(
            llm_perf_path,
            base_url=base_url,
            perf_history_link="perf-history.md",
            sweep_recs=load_llm_sweep_history(llm_sweep_history_path)
            or load_llm_sweeps(llm_sweep_path),
            prefill_sweep_recs=load_llm_prefill_sweep_history(
                llm_prefill_sweep_history_path
            )
            or load_llm_sweeps(llm_prefill_sweep_path),
            history_path=llm_history_path,
            spec_decode_recs=spec_decode_recs,
            accuracy=accuracy,
            image_sweep_recs=image_sweep_recs,
        )
        # The curve tables are wider than the content column next to the
        # navigation and table-of-contents sidebars, so this page hides both.
        return f"""\
---
hide:
  - navigation
  - toc
---
<!-- This file is auto-generated by generate_readme.py. Do not edit manually. -->

# LLMs, VLAs and speech-to-text on NPU

End-to-end inference of decoder-only LLMs, with text or image + text input, vision-language-action (VLA) policies and speech-to-text models on the AMD NPU2 via MLIR-AIR, with bf16 and 4-bit (Q4NX, Q4_0) weights. Models with an FLM link reimplement AMD NPU LLM designs originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM) team, using the higher-level abstractions of the MLIR-AIR dialect; the link points to the original FastFlowLM code. Coverage and performance below are refreshed nightly. Per-model details and source are in [`programming_examples/llms/`]({base_url}llms/).
{llm_section}"""

    # section == "full" (legacy single-page dashboard)
    llm_section = render_llm_benchmark(
        llm_perf_path,
        base_url=base_url,
        sweep_recs=load_llm_sweep_history(llm_sweep_history_path)
        or load_llm_sweeps(llm_sweep_path),
        prefill_sweep_recs=load_llm_prefill_sweep_history(
            llm_prefill_sweep_history_path
        )
        or load_llm_sweeps(llm_prefill_sweep_path),
        history_path=llm_history_path,
        spec_decode_recs=spec_decode_recs,
        accuracy=accuracy,
        image_sweep_recs=image_sweep_recs,
    )
    return (
        _operator_dashboard(base_url=base_url) + llm_section + _getting_started_footer()
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate operator dashboard README.")
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "dashboard.md",
        help="Output file path (default: programming_examples/dashboard.md). CI uses --output for GitHub Pages.",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Base URL prefix for example links (default: relative links)",
    )
    parser.add_argument(
        "--llm-perf",
        default=None,
        help="Path to the nightly perf.json (LLM benchmark artifact). When "
        "absent or missing, the LLM benchmark section is omitted.",
    )
    parser.add_argument(
        "--llm-sweep",
        default=None,
        help="Path to the nightly sweep.json (decode tok/s vs context). Models "
        "present here are rendered as a curve and dropped from the single-point "
        "table. Omitted when absent.",
    )
    parser.add_argument(
        "--llm-history",
        default=None,
        help="Path to history.ndjson. Preferred over --llm-perf for the "
        "benchmark table: newest row per model, so a run that did not measure "
        "a model leaves its previous value in place instead of erasing it.",
    )
    parser.add_argument(
        "--llm-sweep-history",
        default=None,
        help="Path to sweep_history.ndjson. Preferred over --llm-sweep, same "
        "reason as --llm-history.",
    )
    parser.add_argument(
        "--llm-prefill-sweep",
        default=None,
        help="Path to the nightly prefill_sweep.json (TTFT vs padded prefill "
        "length). Rendered as its own curve table. Omitted when absent.",
    )
    parser.add_argument(
        "--llm-prefill-sweep-history",
        default=None,
        help="Path to prefill_sweep_history.ndjson. Preferred over "
        "--llm-prefill-sweep, same reason as --llm-history.",
    )
    parser.add_argument(
        "--llm-image-sweep",
        default=None,
        help="Path to the nightly image_sweep.json (image-turn TTFT per "
        "image-token budget). Rendered as its own table. Omitted when absent.",
    )
    parser.add_argument(
        "--llm-image-sweep-history",
        default=None,
        help="Path to image_sweep_history.ndjson. Preferred over "
        "--llm-image-sweep, same reason as --llm-history.",
    )
    parser.add_argument(
        "--llm-spec-decode",
        default=None,
        help="Path to the nightly full20.json (paired target-only vs "
        "speculative decoding study). Omitted when absent.",
    )
    parser.add_argument(
        "--llm-spec-decode-history",
        default=None,
        help="Path to spec_decode_history.ndjson. Preferred over "
        "--llm-spec-decode, same reason as --llm-history.",
    )
    parser.add_argument(
        "--llm-accuracy-history",
        default=None,
        help="Path to accuracy_history.ndjson (verify/accuracy.py results). "
        "Adds KLD columns to the decode and prefill tables.",
    )
    parser.add_argument(
        "--llm-tasks-history",
        default=None,
        help="Path to tasks_history.ndjson (verify/lm_eval_npu.py results). "
        "Adds GSM8K and MMLU columns to the decode table.",
    )
    parser.add_argument(
        "--section",
        choices=["full", "operators", "llm"],
        default="full",
        help="Which page to emit: full single-page dashboard (default), "
        "operators-only, or the LLMs-on-NPU overview.",
    )
    args = parser.parse_args()

    content = generate_readme(
        base_url=args.base_url,
        llm_perf_path=args.llm_perf,
        section=args.section,
        llm_sweep_path=args.llm_sweep,
        llm_history_path=args.llm_history,
        llm_sweep_history_path=args.llm_sweep_history,
        llm_prefill_sweep_path=args.llm_prefill_sweep,
        llm_prefill_sweep_history_path=args.llm_prefill_sweep_history,
        llm_spec_decode_path=args.llm_spec_decode,
        llm_spec_decode_history_path=args.llm_spec_decode_history,
        llm_accuracy_history_path=args.llm_accuracy_history,
        llm_tasks_history_path=args.llm_tasks_history,
        llm_image_sweep_path=args.llm_image_sweep,
        llm_image_sweep_history_path=args.llm_image_sweep_history,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Explicit encoding: the tables carry the verify/status emoji, and on a
    # Windows checkout the default (cp1252) raises UnicodeEncodeError on them.
    args.output.write_text(content, encoding="utf-8")
    print(f"Generated {args.output}")
