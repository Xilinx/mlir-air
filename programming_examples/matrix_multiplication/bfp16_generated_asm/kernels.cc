// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The two C-tile helpers of the generated-asm GEMM (gen/g2.py writes
// gemm_stripe itself): clear the f32 accumulator, and cast it to bf16 in
// place once per tile (round to nearest even, as the generated kernel's
// conversions).

#include <aie_api/aie.hpp>

extern "C" {

// c[0 .. n) = 0.0f; n is a multiple of 16. One 64 B store per cycle.
void zero_c_f32(float *__restrict c, int n) {
  const aie::vector<float, 16> z = aie::zeros<float, 16>();
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < n; i += 16) {
    aie::store_v(c, z);
    c += 16;
  }
}

// d[i] = bf16(s[i]) for i in [0, n), n a multiple of 128 (round to nearest
// even). d may be s: the bf16 results of a block land below the f32 values of
// every later block, so the loads of a block may go ahead of the stores of the
// earlier ones, which is all `__restrict` lets the compiler do here (a
// pipelined load and store per cycle).
void c_f32_to_bf16(float *__restrict s, bfloat16 *__restrict d, int n) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(2)
  for (int i = 0; i < n; i += 128) {
    aie::accum<accfloat, 32> a0, a1, a2, a3;
    a0.from_vector(aie::load_v<32>(s));
    a1.from_vector(aie::load_v<32>(s + 32));
    a2.from_vector(aie::load_v<32>(s + 64));
    a3.from_vector(aie::load_v<32>(s + 96));
    s += 128;
    aie::store_v(d, a0.template to_vector<bfloat16>());
    aie::store_v(d + 32, a1.template to_vector<bfloat16>());
    aie::store_v(d + 64, a2.template to_vector<bfloat16>());
    aie::store_v(d + 96, a3.template to_vector<bfloat16>());
    d += 128;
  }
}

} // extern "C"
