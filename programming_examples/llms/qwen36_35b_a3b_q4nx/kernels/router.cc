// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Qwen4's router core: the top-k and its softmax, and the logits from the
// GEMV array, transcribed from FastFlowLM's
// FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding (router.cc, sort.hpp,
// nonLinearFunction.h): a partial selection of the TOP_K largest logits, then
// a float32 softmax over those alone. Built for size: the core's program
// memory also holds its DMA issue code.

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {

#ifndef MOE_N_EXPERTS
#define MOE_N_EXPERTS 256
#endif
constexpr int N_EXPERTS = MOE_N_EXPERTS;
constexpr int TOP_K = 8;

} // namespace

#define ROUTER_SIZE __attribute__((minsize))

extern "C" {

// index[0:TOP_K] = the experts of the TOP_K largest logits, largest first,
// offset by base; score[0:TOP_K] = their softmax. FastFlowLM's selection: a
// swap can move a lower expert behind an equal logit. logits is reordered in
// place.
ROUTER_SIZE void router_topk(float *__restrict logits,
                             int32_t *__restrict index, float *__restrict score,
                             int32_t base) {
  int idx[N_EXPERTS];
  for (int i = 0; i < N_EXPERTS; i++)
    idx[i] = i;
  // max_j, the first position >= i of the largest logit, by vector
  // max-reductions and compares
  constexpr int L = 16;
  for (int i = 0; i < TOP_K; i++) {
    aie::vector<float, L> first = aie::load_v<L>(logits);
    for (int l = 0; l < i; l++)
      first[l] = -3.0e38f;
    aie::vector<float, L> m = first;
    for (int q = L; q < N_EXPERTS; q += L)
      m = aie::max(m, aie::load_v<L>(logits + q));
    const float mx = aie::reduce_max(m);
    int max_j = i;
    for (int q = 0; q < N_EXPERTS; q += L) {
      const uint32_t hit =
          aie::eq(q ? aie::load_v<L>(logits + q) : first, mx).to_uint32();
      if (hit) {
        max_j = q + __builtin_ctz(hit);
        break;
      }
    }
    if (max_j != i) {
      float td = logits[i];
      logits[i] = logits[max_j];
      logits[max_j] = td;
      int ti = idx[i];
      idx[i] = idx[max_j];
      idx[max_j] = ti;
    }
  }
  constexpr float log2_e = 1.44269504088896341f;
  // 2^-127 flushes to zero, so the lanes past TOP_K drop out of the sum
  aie::vector<float, 16> t = aie::broadcast<float, 16>(-127.0f);
  for (int i = 0; i < TOP_K; i++)
    t.set((logits[i] - logits[0]) * log2_e, i);
  aie::vector<bfloat16, 16> e = aie::exp2<bfloat16>(t);
  float sum = 0.0f;
  for (int i = 0; i < TOP_K; i++)
    sum += (float)e.get(i);
  const float inv = 1.0f / sum;
  for (int i = 0; i < TOP_K; i++) {
    index[i] = idx[i] + base;
    score[i] = (float)e.get(i) * inv;
  }
}

// router_topk of layer b of the run: its experts' rows start at
// a + N_EXPERTS b
void router_topk_at(float *__restrict logits, int32_t *__restrict index,
                    float *__restrict score, int32_t a, int32_t b) {
  router_topk(logits, index, score, a + N_EXPERTS * b);
}

// logits[k] = u[2 k] + u[2 k + 1]: the logits as a GEMV array round of bf16
// hi / lo pairs (Qwen4's gemv.bf16_step16)
ROUTER_SIZE void router_logits_round(bfloat16 *__restrict u,
                                     float *__restrict logits) {
  for (int k = 0; k < N_EXPERTS; k++)
    logits[k] = (float)u[2 * k] + (float)u[2 * k + 1];
}

} // extern "C"
