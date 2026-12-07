// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
///@file hy-memory-30b-a3b.h
///@brief Hy-Memory-30B-A3B: 48 GQA attention layers, hidden 2048, MoE FFN.
/// Its decode is llms/hy_memory_30b_a3b_q4nx; this header serves the
/// attention and rope kernels it shares with this engine.
#ifndef __HY_MEMORY_30B_A3B_H__
#define __HY_MEMORY_30B_A3B_H__

#if MODEL_TYPE == HY_MEMORY_30B_A3B
constexpr int MODEL_DIM = 2048;
// 32 query heads, 4 KV heads, head dim 128 (1 KV head and 8 query heads per
// CU), q/k RMSNorm, RoPE over the whole head
constexpr int NUM_ATTN_HEADS = 32;
constexpr int NUM_KV_HEADS = 4;
constexpr int DH = 128;
#define HAS_QK_NORM
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define ATTN_NO_CONV_O_PASS
constexpr float ATTN_SCALE = 0.08838834764831845f; // 1/sqrt(128)
constexpr int INTERMEDIATE_SIZE = 768;
#define A_FUNC A_SILU
constexpr int VOCAB_SIZE = 120832;
// input / post-attention norms and the per-head q / k norms
#ifndef RMS_NORM_EPS
#define RMS_NORM_EPS 1e-5f
#endif

constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE = 32;
#endif

#endif // __HY_MEMORY_30B_A3B_H__
