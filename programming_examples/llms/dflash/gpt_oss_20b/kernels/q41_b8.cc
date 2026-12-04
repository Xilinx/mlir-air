// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// One Q4_1 block of the GPT-OSS bundle (32 rows x 128 columns, 2560 bytes, as
// FastFlowLM stores it) against 8 token rows:
//
//   y[t][r] = sum_g sc[g][r] (x_g[t] . q_g[r]) + mn[g][r] sum(x_g[t])
//
// over the block's four 32-column groups g. The nibbles go into the bfp16
// matmul as they are, exact integers with one shared exponent, and the bf16
// scale and min are folded in per group as two bf16 limbs of the float32
// group sums.
//
// Block: scale bf16 [4 groups][32 rows], min bf16 [4][32], then nibbles
//   [2 stripes][128 cols][8 bytes], byte k of a stripe holding its rows 2k
//   (low nibble) and 2k + 1 (high).
// x:   bfp16 tiles [2 limbs][16 col tiles][8 tokens][9 bytes] (exponent, 8
//      mantissas), x ~ hi + lo
// acc: f32 [4 row tiles][8 tokens][8 rows]

#include "b8_common.h"

namespace {

using namespace b8;

constexpr int ROWS = 32, GROUPS = 4;
constexpr int MIN_OFF = GROUPS * ROWS * 2; // bytes
constexpr int NIB_OFF = 2 * MIN_OFF;
constexpr int STRIPE = 128 * 8;

// acc[J] += limbs(p) * sc + limbs(ps) * mn, row tile J's 8 rows
template <int J>
inline void fold(ACC p, VB psh, VB psl, aie::vector<bf16, 32> sc,
                 aie::vector<bf16, 32> mn, float *acc) {
  VB scj = cols8(sc.template extract<8>(J));
  VB mnj = cols8(mn.template extract<8>(J));
  VB ph, pl;
  limbs(p, ph, pl);
  ACC a;
  a.from_vector(aie::load_v<64>(acc + J * 64));
  a = aie::mac(a, ph, scj);
  a = aie::mac(a, pl, scj);
  a = aie::mac(a, psh, mnj);
  a = aie::mac(a, psl, mnj);
  aie::store_v(acc + J * 64, a.template to_vector<float>());
}

// One stripe: row tiles 2S and 2S + 1. Stripe 0 also takes each token's sum
// of x per group (x . 1), which stripe 1 reuses.
template <int S>
inline void stripe(const uint8_t *x, const uint8_t *w, float *acc, VB *psh,
                   VB *psl) {
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 ov = {aie::broadcast<int8, 64>(1), ex};
  const BV ones(ov);
  BS xa((const bfp16ebs8 *)x), xl((const bfp16ebs8 *)(x + X_LIMB));
  const uint8_t *q = w + NIB_OFF + S * STRIPE;
  for (int g = 0; g < GROUPS; g++)
    chess_prepare_for_pipelining {
      ACC pa = aie::zeros<accfloat, 64>(), pb = pa, ps = pa;
#pragma clang loop unroll(full)
      for (int k = 0; k < 4; k++) {
        aie::vector<int8, 64> lo, hi;
        stripe_tiles(unpack64(q), lo, hi);
        q += 64;
        BV A, Al;
        xa >> A;
        xl >> Al;
        v64bfp16ebs8 vl = {lo, ex}, vh = {hi, ex};
        pa = mma(pa, A, BV(vl));
        pa = mma(pa, Al, BV(vl));
        pb = mma(pb, A, BV(vh));
        pb = mma(pb, Al, BV(vh));
        if constexpr (S == 0) {
          ps = mma(ps, A, ones);
          ps = mma(ps, Al, ones);
        }
      }
      aie::vector<bf16, 32> sc = aie::load_v<32>((const bf16 *)w + g * ROWS);
      aie::vector<bf16, 32> mn =
          aie::load_v<32>((const bf16 *)(w + MIN_OFF) + g * ROWS);
      if constexpr (S == 0)
        limbs(ps, psh[g], psl[g]);
      fold<2 * S>(pa, psh[g], psl[g], sc, mn, acc);
      fold<2 * S + 1>(pb, psh[g], psl[g], sc, mn, acc);
    }
}

} // namespace

extern "C" {

void q41_b8_zero(float *__restrict acc) {
  for (int i = 0; i < NT * 64; i += 32)
    aie::store_v(acc + i, aie::zeros<float, 32>());
}

// acc += the block applied to x (one column block's bfp16 tiles)
void q41_b8_block(uint8_t *__restrict x, uint8_t *__restrict w,
                  float *__restrict acc) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  VB psh[GROUPS], psl[GROUPS];
  stripe<0>(x, w, acc, psh, psl);
  stripe<1>(x, w, acc, psh, psl);
}

// y[token][32 rows] = acc, float32: rounding the outputs to bf16 costs
// GPT-OSS more than its matmuls do
void q41_b8_flush(float *__restrict acc, float *__restrict y) {
  for (int t = 0; t < 8; t++)
    for (int j = 0; j < NT; j++)
      aie::store_v(y + t * 32 + j * 8, aie::load_v<8>(acc + (j * 8 + t) * 8));
}

} // extern "C"
