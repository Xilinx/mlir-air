// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// attn.cc's q.k step (gpt_attn_qk_blk) with q.k in native bf16, for the qk
// cores. The kernels are otherwise built with
// AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, where each 8 elements of q and k
// along the head dimension share one exponent. The q / k biases leave a few
// channels of gpt-oss's q and k far larger than the rest, and the shared
// exponent rounds the rest away: the scores, and with them the softmax, lose
// most of their precision (as in fused_decode's Qwen2.5-7B,
// ATTN_QK_NATIVE_BF16). The kv cores keep attn.o, whose probabilities x V
// product stays in BFP16.
#undef AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
#include "attn.cc"
