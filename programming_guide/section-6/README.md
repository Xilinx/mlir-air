<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 6 - Example designs

The [programming_examples](../../programming_examples/) directory contains designs that apply the constructs of this guide to complete operators and models. Each runs from its directory with `make run` and prints its AIR IR with `make print`. Most document their design decisions in the module docstring of the main Python file. This section groups them by topic, in an order suitable for reading after the guide. The column *Sections* lists the parts of the guide each design builds on.

## Data movement

| Design | Description | Sections |
|---|---|---|
| [passthrough](../../programming_examples/passthrough/) | A vector copied in chunks, in three variants: DMA, channel, and external kernel | 1, 2c, 4b |
| [shim_dma_2d](../../programming_examples/shim_dma_2d/), [segment_alloc](../../programming_examples/segment_alloc/) | A 2-D tile read from L3, directly and through L2 | 2a, 2b |
| [matrix_scalar_add](../../programming_examples/matrix_scalar_add/) | A tiled image plus a constant, on one or several cores, with DMA or channels; the README contains exercises | 1, 2a, 2c |
| [data_transfer_transpose](../../programming_examples/data_transfer_transpose/) | Transposition by access pattern (32-bit) and by kernel (`bf16`) | 2a, 4b |
| [channel_examples](../../programming_examples/channel_examples/) | Channel patterns: hierarchical L3→L2→L1, bundles, broadcast to one or several herds, core-to-core exchange, packet switching | 2c, 2d |
| [segment_unroll](../../programming_examples/segment_unroll/) | A segment with an iteration space: each point is a spatial copy of the segment | 2b, 2c |
| [herd_dataflow](../../programming_examples/herd_dataflow/) | A three-herd pipeline with L1-to-L1 channels, a cascade and an external kernel; includes a hand-written AIR MLIR version | 2d, 4b |
| [cascade_reduction](../../programming_examples/cascade_reduction/) | Four cores chained by a cascade channel | 2d |
| [conditional_branching](../../programming_examples/conditional_branching/) | Control flow on a runtime parameter with `air.ops.branch` | 1 |
| [shared_l1_single_herd](../../programming_examples/shared_l1_single_herd/), [shared_l1_multi_herd](../../programming_examples/shared_l1_multi_herd/) | Cores exchanging data through an L1 buffer shared between neighboring tiles (npu1) | 2d |

## Elementwise operators and normalization

| Design | Description | Sections |
|---|---|---|
| [eltwise_add](../../programming_examples/eltwise_add/), [eltwise_add_with_l2](../../programming_examples/eltwise_add_with_l2/), [eltwise_mul](../../programming_examples/eltwise_mul/) | One- and two-dimensional elementwise arithmetic; tile sizes derived from the L1 budget | 3, 4a |
| [relu](../../programming_examples/relu/), [leaky_relu](../../programming_examples/leaky_relu/), [sigmoid](../../programming_examples/sigmoid/), [silu](../../programming_examples/silu/), [gelu](../../programming_examples/gelu/), [swiglu](../../programming_examples/swiglu/), [silu_and_mul](../../programming_examples/silu_and_mul/), [gelu_and_mul](../../programming_examples/gelu_and_mul/), [axpy](../../programming_examples/axpy/) | Activation functions and fused elementwise operators in `air.api` | 4a |
| [primitives](../../programming_examples/primitives/) | One design per vector or scalar operation (arithmetic, comparison, reductions, `exp`, `rsqrt`, casts); a reference for what `air.api` lowers | 4a |
| [sine_cosine](../../programming_examples/sine_cosine/) | Elementwise sine and cosine with a hand-written kernel | 4b |
| [softmax](../../programming_examples/softmax/) | Row softmax with an external kernel | 4b |
| [rms_norm](../../programming_examples/rms_norm/), [weighted_rms_norm](../../programming_examples/weighted_rms_norm/), [layer_norm](../../programming_examples/layer_norm/) | Normalizations: reductions and broadcasts in `air.api`, and an external-kernel variant | 4a, 4b |
| [rope_lut](../../programming_examples/rope_lut/), [rope_sincos](../../programming_examples/rope_sincos/) | Rotary position embedding from a lookup table or with on-chip sine and cosine | 4a, 4b |

## Linear algebra

| Design | Description | Sections |
|---|---|---|
| [vector_matrix_multiplication](../../programming_examples/vector_matrix_multiplication/) | Vector-matrix products in `bf16`, `int8` and block-quantized `int8` on one core; operands packed by the DMAs | 2a, 2b, 4b |
| [matrix_vector_multiplication](../../programming_examples/matrix_vector_multiplication/) | Matrix-vector products, including a cascade-reduced variant and `int4` AWQ weights | 2d, 4b |
| [matrix_multiplication](../../programming_examples/matrix_multiplication/) | GEMM in `bf16`, `int8`, `int16`, `bfp16` and mixed precision on herds from 2×2 to 8×4, with L2 staging, broadcast and ping-pong buffering; some variants generate the AIR IR from `linalg` with the transform dialect | 2–5 |
| [dequant_awq](../../programming_examples/dequant_awq/) | AWQ `int4` to `bf16` dequantization | 4b |

The [GEMM case study](../../docs/GEMMCaseStudy.md) takes a matrix multiplication through every stage of the pipeline described in Section 5.

## Convolution and pooling

| Design | Description | Sections |
|---|---|---|
| [conv2d](../../programming_examples/conv2d/) | A 2-D convolution on one compute tile | 1, 2a |
| [conv2d_14x14](../../programming_examples/conv2d_14x14/), [conv1d_depthwise](../../programming_examples/conv1d_depthwise/), [average_pool](../../programming_examples/average_pool/) | Convolutions and pooling over multiple cores | 2–4 |
| [bottleneck](../../programming_examples/bottleneck/) | A ResNet bottleneck block | 2–4 |

## Attention and language models

| Design | Description | Sections |
|---|---|---|
| [flash_attention](../../programming_examples/flash_attention/) | FlashAttention in three formulations: layer by layer, dataflow across herds, and fused kernels | 2–5 |
| [attention_decode](../../programming_examples/attention_decode/), [ffn_swiglu](../../programming_examples/ffn_swiglu/), [decode_ffn_swiglu](../../programming_examples/decode_ffn_swiglu/), [llama2_mha](../../programming_examples/llama2_mha/) | Decoder-layer building blocks | 2–5 |
| [fused_decode](../../programming_examples/fused_decode/), [fused_decode_gdn](../../programming_examples/fused_decode_gdn/), [fused_decode_ple](../../programming_examples/fused_decode_ple/) | A complete decoder layer stack in a single invocation (npu2) | 2–5 |
| [mnist_fc](../../programming_examples/mnist_fc/) | A fully connected MNIST classifier, built from separately tested operators | 3, 4 |
| [llms](../../programming_examples/llms/) | End-to-end LLM inference on npu2: prefill and decode for about forty models, each verified against a Hugging Face reference | all |

In `llms/`, [llama32_1b](../../programming_examples/llms/llama32_1b/) is the reference design, with an architecture description. [kernel_registry](../../programming_examples/kernel_registry/) records the operator and shape combinations that have been validated on hardware, with their tolerances.

## Other interfaces

Some designs, in particular older ones and those that need constructs outside `air.api`, build the module with the generated MLIR Python bindings directly (`air.dialects.air`, `@module_builder`). The IR they produce is of the same kind and is compiled by the same pipeline. AIR can also be generated from other frontends: several `matrix_multiplication` variants (for example `bf16/run.py`) derive their AIR IR from `linalg` operations using the transform dialect, and the [Triton-XDNA](https://github.com/amd/Triton-XDNA) project compiles Triton kernels to AIR.

-----
[Prev](../section-5/) &middot; [Top](..)
