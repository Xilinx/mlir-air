// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// out = alpha * x + y over n bf16 elements; n is a multiple of 16 and at
// least 128.

#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" {

void scaled_add_bf16(bfloat16 *__restrict x, bfloat16 *__restrict y,
                     bfloat16 *__restrict out, float alpha, int32_t n) {
  constexpr int V = 16;
  event0();
  const bfloat16 a = (bfloat16)alpha;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < n / V; i++) {
    aie::vector<bfloat16, V> xv = aie::load_v<V>(x);
    aie::vector<bfloat16, V> yv = aie::load_v<V>(y);
    aie::accum<accfloat, V> acc(yv);
    acc = aie::mac(acc, xv, a);
    aie::store_v(out, acc.template to_vector<bfloat16>());
    x += V;
    y += V;
    out += V;
  }
  event1();
}

} // extern "C"
