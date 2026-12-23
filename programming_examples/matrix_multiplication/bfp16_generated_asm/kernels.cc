// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The two C-tile helpers of the generated-asm GEMM (gen/g2.py writes
// gemm_stripe itself): clear the f32 accumulator, and cast it to bf16 in
// place once per tile (round to nearest even).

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

// d[i] = bf16(s[i]) for i in [0, n) (round to nearest even); n is a multiple
// of 128 and at least 256 (a C tile). d may be s (the caller casts in place):
// the loads of each 128-value block are issued before the stores of the block
// ahead of it, and those stores (bf16, below the f32 values of every block not
// yet loaded) overwrite nothing still to be read, so the result is the same
// aliased or not; the one-block lookahead keeps a load and a store per cycle
// without `__restrict`.
void c_f32_to_bf16(float *s, bfloat16 *d, int n) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::vector<float, 32> v0 = aie::load_v<32>(s), v1 = aie::load_v<32>(s + 32),
                         v2 = aie::load_v<32>(s + 64),
                         v3 = aie::load_v<32>(s + 96);
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int i = 128; i < n; i += 128) {
    s += 128;
    aie::accum<accfloat, 32> a0, a1, a2, a3;
    a0.from_vector(v0);
    a1.from_vector(v1);
    a2.from_vector(v2);
    a3.from_vector(v3);
    v0 = aie::load_v<32>(s);
    v1 = aie::load_v<32>(s + 32);
    v2 = aie::load_v<32>(s + 64);
    v3 = aie::load_v<32>(s + 96);
    aie::store_v(d, a0.template to_vector<bfloat16>());
    aie::store_v(d + 32, a1.template to_vector<bfloat16>());
    aie::store_v(d + 64, a2.template to_vector<bfloat16>());
    aie::store_v(d + 96, a3.template to_vector<bfloat16>());
    d += 128;
  }
  aie::accum<accfloat, 32> a0, a1, a2, a3;
  a0.from_vector(v0);
  a1.from_vector(v1);
  a2.from_vector(v2);
  a3.from_vector(v3);
  aie::store_v(d, a0.template to_vector<bfloat16>());
  aie::store_v(d + 32, a1.template to_vector<bfloat16>());
  aie::store_v(d + 64, a2.template to_vector<bfloat16>());
  aie::store_v(d + 96, a3.template to_vector<bfloat16>());
}

} // extern "C"
