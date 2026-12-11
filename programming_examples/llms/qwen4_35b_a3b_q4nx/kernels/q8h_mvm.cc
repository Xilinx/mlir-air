// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Q8_0 GEMV on one 16-row half block in FastFlowLM's Qwen4 decode unit,
// transcribed from FLM_Xclbin/Qwen4/decode_layer/kernel/decode_core.cc
// (gemv_q8): per 32-column group g, p = sum q x (int8 as exact bf16, float32
// accumulation), then acc += p d[g][row] with p as two bf16 limbs.
//
// Unit (4736 bytes, FLM qwen4_moe_decode.cpp q8_to_npu): d bf16 [8 g][16 r],
// then q int8 [2 hp][32 kt][8 r][8 k] (row 8 hp + r, column 8 kt + k), then
// 384 bytes of zeros. A 32-row block of the bundle is two units (h = 0: rows
// 0..15, h = 1: rows 16..31), so one Q4_K block's unit size carries both
// formats through the decode's GEMV array.
//
// The array calls a step per unit with i = 2 cb + h and one flush per row
// block. The step reduces its 8 lanes per row into acc[16 h + row] (float32);
// acc[32:64] (the Q4_K min path) stays zero, so q4k_flush ends the row.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "aie_kernels/aie_kernel_utils.h"

using bf16 = bfloat16;

namespace q8h {

constexpr int COLS = 256, GROUPS = 8, ROWS = 16;

// lane r * 8 + k = v[k]
inline aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
  aie::vector<bf16, 16> v16 = aie::concat(v, v);
  aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
  return aie::concat(v32, v32);
}

// lane r * 8 + k = v[r]
inline aie::vector<bf16, 64> splat8(aie::vector<bf16, 8> v) {
  return aie::transpose(rep8(v), 8, 8);
}

} // namespace q8h

extern "C" {

// Unit i = 2 cb + h of a row block against x_full[256 cb ..]; cb == 0 starts
// rows 16 h .. 16 h + 15 (i == 0 also clears the min path).
void q8h_step(bf16 *__restrict x_full, uint8_t *__restrict w,
              float *__restrict acc, int i) {
#ifdef DECODE_ROUND_NEAREST
  ::aie::set_rounding(aie::rounding_mode::conv_even);
#endif
  const int cb = i >> 1, h = i & 1;
  const bf16 *x = x_full + cb * q8h::COLS;
  const bf16 *d = (const bf16 *)w;
  float *a = acc + q8h::ROWS * h;
  if (cb == 0) {
    aie::store_v(a, aie::zeros<float, q8h::ROWS>());
    if (h == 0)
      aie::store_v(acc + 2 * q8h::ROWS, aie::zeros<float, 2 * q8h::ROWS>());
  }
  for (int hp = 0; hp < 2; hp++) {
    const int8_t *q = (const int8_t *)(w + 256 + 2048 * hp);
    aie::accum<accfloat, 64> c = aie::zeros<accfloat, 64>();
    AIE_LOOP_RANGE(q8h::GROUPS, q8h::GROUPS)
    for (int g = 0; g < q8h::GROUPS; g++) {
      aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; j++) {
        const int kt = 4 * g + j;
        aie::accum<accfloat, 64> wq;
        wq.from_vector(aie::to_float(aie::load_v<64>(q + 64 * kt), 0));
        p = aie::mac(p, wq.to_vector<bf16>(),
                     q8h::rep8(aie::load_v<8>(x + 8 * kt)));
      }
      const aie::vector<float, 64> pf = p.to_vector<float>();
      const aie::vector<bf16, 64> p0 =
          aie::accum<accfloat, 64>(pf).to_vector<bf16>();
      const aie::vector<float, 64> r =
          aie::sub(pf, aie::accum<accfloat, 64>(p0).to_vector<float>());
      const aie::vector<bf16, 64> s =
          q8h::splat8(aie::load_v<8>(d + q8h::ROWS * g + 8 * hp));
      c = aie::mac(c, p0, s);
      c = aie::mac(c, aie::accum<accfloat, 64>(r).to_vector<bf16>(), s);
    }
    const aie::vector<float, 64> cv = c.to_vector<float>();
    for (int r = 0; r < 8; r++)
      a[8 * hp + r] += aie::reduce_add(cv.extract<8>(r));
  }
}

} // extern "C"
