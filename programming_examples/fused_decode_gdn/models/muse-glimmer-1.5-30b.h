// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
///@file muse-glimmer-1.5-30b.h
///@brief Muse Glimmer 1.5 30B (text): 52 dense gated attention layers, three
/// sliding-window (2048) layers with RoPE to one full-attention layer without
/// (layer % 4 == 3), hidden 6656. Its decode is llms/muse_glimmer15_30b_q4nx;
/// this header serves the attention and rope kernels it shares with this
/// engine.
#ifndef __MUSE_GLIMMER_1_5_30B_H__
#define __MUSE_GLIMMER_1_5_30B_H__

#if MODEL_TYPE == MUSE_GLIMMER_1_5_30B
constexpr int MODEL_DIM = 6656;
// attention: 32 query heads, 2 KV heads, head dim 128. The kernels take one KV
// head and 8 query heads at a time (1x8x1): each KV head serves 16 query
// heads, so it is taken twice, 8 query heads each time (4 KV heads to the
// kernels, as FastFlowLM's). q / k RMSNorm (the model's weightless norm; the
// q scale qk_scale_factor rides on the norm weights), RoPE over the whole head
#define HAS_QK_NORM
#define ATTN_IMPL ATTN_IMPL_1x8x1
constexpr int NUM_ATTN_HEADS = 32;
constexpr int NUM_KV_HEADS = 4;
constexpr int DH = 128;
// the gate multiplies o in its own core, not in attn_kv
#define ATTN_NO_CONV_O_PASS
constexpr float ATTN_SCALE = 0.08838834764831845f; // 1/sqrt(128)
constexpr int INTERMEDIATE_SIZE = 19968;
#define A_FUNC A_SILU
constexpr int VOCAB_SIZE = 202048;

constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE = 32;
#endif

#endif // __MUSE_GLIMMER_1_5_30B_H__
