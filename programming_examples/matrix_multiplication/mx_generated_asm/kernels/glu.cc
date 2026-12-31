// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gemm_mx_glu(gu, h): the GLU epilogue of a 64 x 64 block of C, bf16 [64][gate
// 32 | up 32] -> h bf16 [64][32], h = silu(gate) up with silu(x) = x / 2 (1 +
// tanh(x / 2)) (AIE4 vector tanh); h may overwrite gu. GLU_U rows an iteration.
#include <aie_api/aie.hpp>
#include <cstdint>
#ifndef GLU_U
#define GLU_U 4
#endif
using vb = aie::vector<bfloat16, 32>;
using af = aie::accum<accfloat, 32>;
extern "C" void gemm_mx_glu(const bfloat16 *gu, bfloat16 *h) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 half = 0.5f;
  const bfloat16 *g = gu;
  bfloat16 *o = h;
  for (int r = 0; r < 64 / GLU_U; r++) {
#pragma clang loop unroll(full)
    for (int k = 0; k < GLU_U; k++) {
      vb x = aie::load_v<32>(g), u = aie::load_v<32>(g + 32);
      g += 64;
      af xh = aie::mul(x, half);
      vb th = __builtin_aie4_tanh((v32accfloat)xh);
      af s = aie::mac(xh, xh.to_vector<bfloat16>(), th);
      aie::store_v(o,
                   aie::mul(s.to_vector<bfloat16>(), u).to_vector<bfloat16>());
      o += 32;
    }
  }
}

// gemm_mx_h2mx(c): h bf16 [64][32] -> MXINT8 rows [64][36] (an exponent per 8
// values, then 8 int8), in place: a pair of rows takes 72 bytes in MXINT8 and
// 128 in bf16, so the stores never reach rows not yet read.
extern "C" void gemm_mx_h2mx(int8_t *c) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *h = (const bfloat16 *)c;
  auto *p = (v64mxint8_ebs8_unaligned *)c;
  fifo_state_t s;
  fifo_st_reset(s);
  for (int r = 0; r < 32; r += 8) {
    aie::accum<accfloat, 64> a[8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) {
      aie::accum<accfloat, 32> lo, hi;
      lo.from_vector(aie::load_v<32>(h + 64 * (r + k)));
      hi.from_vector(aie::load_v<32>(h + 64 * (r + k) + 32));
      a[k] = aie::concat(lo, hi);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++)
      fifo_st_push_conv_v64mxint8_ebs8(p, a[k], s);
  }
  // 2304 bytes are 18 whole 128-byte lines: nothing is left in the store FIFO
}
