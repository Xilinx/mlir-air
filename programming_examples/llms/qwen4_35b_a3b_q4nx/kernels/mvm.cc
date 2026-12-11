// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The decode GEMV array's kernels as one object: Qwen3.6's Q4_K block step
// and flush (the routed experts), the Q8_0 half-block step (every dense
// projection) and the bf16 quarter-block step (the n-gram block's and the
// indexer's bf16 matrices), which end their row blocks through the same
// flush.

#include "bf16_mvm.cc"
#include "q4k_mvm.cc"
#include "q8h_mvm.cc"

#include "f32_math.h"

// The same steps on the array's second x buffer (an AIR extern has one
// buffer shape), x read xo column blocks in: the shared expert's down (xo 0)
// and the experts' down, each column's expert's input at its offset.
extern "C" {
void q8h_step_s(bf16 *__restrict x, uint8_t *__restrict w,
                float *__restrict acc, int i, int xo) {
  q8h_step(x + 256 * xo, w, acc, i);
}
// A mixer's down projection on the first x buffer, a pair of streams [x_a |
// x_b]: odd columns read x_b (D wide), even ones x_a (hc_host.mixer_units).
void q8h_step_p(bf16 *__restrict x, uint8_t *__restrict w,
                float *__restrict acc, int i, int col) {
  q8h_step(x + 2048 * (col & 1), w, acc, i);
}
// The router GEMV on the array (the router core keeps only the top-k; see
// router.cc ROUTER_CORE_ONLY): a core's 16 of the 256 logits over all of x,
// unit i = 2 cb + q (rows 8 q .. of the 16, column block cb; bf16_step's
// layout). After the
// last unit the float32 sums become bf16 hi / lo pairs, acc[2 r] and
// acc[2 r + 1] (acc[32:64] zero), which q4k_flush emits as they are: the
// router core adds each pair back (router.cc router_logits_round).
void bf16_step16(bf16 *__restrict x, uint8_t *__restrict w,
                 float *__restrict acc, int i) {
  const int cb = i >> 1, q = i & 1;
  bf16_step(x, w, acc, 4 * cb + q);
  if (i == 2 * 8 - 1) {
    float hl[32];
    for (int r = 0; r < 16; r++) {
      const bf16 h = (bf16)acc[r];
      hl[2 * r] = (float)h;
      hl[2 * r + 1] = acc[r] - (float)h;
    }
    for (int k = 0; k < 32; k++)
      acc[k] = hl[k];
  }
}
// A mixer's up projection (one column block, units 0 and 1): after the last
// unit the row sums become sigmoid(bf16(sum)) (f32_math sigmoid_native), the
// gates the HC core mixes with (hcore.cc hc_mix), so that core only
// multiplies and adds; acc[32:64] stays zero, q4k_flush emits them as bf16.
void q8h_step_sig(bf16 *__restrict x, uint8_t *__restrict w,
                  float *__restrict acc, int i) {
  q8h_step(x, w, acc, i);
  if (i == 1) {
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    for (int k = 0; k < 2 * q8h::ROWS; k += f32_math::V) {
      aie::accum<accfloat, f32_math::V> a;
      a.from_vector(aie::load_v<f32_math::V>(acc + k));
      aie::store_v(acc + k, f32_math::sigmoid_native(a.to_vector<bf16>()));
    }
  }
}
void q4k_step_s(bf16 *__restrict x, uint8_t *__restrict w,
                float *__restrict acc, int cb, int xo) {
  q4k_step(x + 256 * xo, w, acc, cb);
}
} // extern "C"
