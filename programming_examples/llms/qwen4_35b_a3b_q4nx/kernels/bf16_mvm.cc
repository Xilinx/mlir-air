// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// bf16 GEMV on one 8-row quarter of a 32 x 256 block, in a unit of the
// decode GEMV array (4736 bytes): w bf16 [32 kt][8 r][8 k] (row r, column
// 8 kt + k; 4096 bytes), then 640 bytes of zeros. For the bf16 matrices the
// bundle keeps (the n-gram block's key and value, the indexer's q and k),
// laid out like the Q8 half block (q8h_mvm.cc): products of rep8(x) against
// 64 weights, float32 accumulation, 8 lanes per row reduced at the end.
//
// The array calls a step per unit with i = 4 cb + q (rows 8 q .. 8 q + 7 of
// the row block) and ends the row block with q4k_flush: acc[32:64] (the
// Q4_K min path) stays zero.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "aie_kernels/aie_kernel_utils.h"

using bf16 = bfloat16;

namespace bf16_mvm {

constexpr int COLS = 256, ROWS = 8, KT = COLS / 8;

// lane r * 8 + k = v[k]
inline aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
  aie::vector<bf16, 16> v16 = aie::concat(v, v);
  aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
  return aie::concat(v32, v32);
}

} // namespace bf16_mvm

extern "C" {

// Unit i = 4 cb + q of a row block against x_full[256 cb ..]; cb == 0 starts
// rows 8 q .. 8 q + 7 (i == 0 also clears the min path).
void bf16_step(bf16 *__restrict x_full, uint8_t *__restrict w,
               float *__restrict acc, int i) {
#ifdef DECODE_ROUND_NEAREST
  ::aie::set_rounding(aie::rounding_mode::conv_even);
#endif
  const int cb = i >> 2, q = i & 3;
  const bf16 *x = x_full + cb * bf16_mvm::COLS;
  const bf16 *wb = (const bf16 *)w;
  float *a = acc + bf16_mvm::ROWS * q;
  if (cb == 0) {
    aie::store_v(a, aie::zeros<float, bf16_mvm::ROWS>());
    if (q == 0)
      aie::store_v(acc + 32, aie::zeros<float, 32>());
  }
  aie::accum<accfloat, 64> c = aie::zeros<accfloat, 64>();
  AIE_LOOP_RANGE(bf16_mvm::KT, bf16_mvm::KT)
  for (int kt = 0; kt < bf16_mvm::KT; kt++)
    c = aie::mac(c, aie::load_v<64>(wb + 64 * kt),
                 bf16_mvm::rep8(aie::load_v<8>(x + 8 * kt)));
  const aie::vector<float, 64> cv = c.to_vector<float>();
  for (int r = 0; r < bf16_mvm::ROWS; r++)
    a[r] += aie::reduce_add(cv.extract<8>(r));
}

} // extern "C"
