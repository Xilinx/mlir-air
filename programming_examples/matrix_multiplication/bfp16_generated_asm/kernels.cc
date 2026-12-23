// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The two C-tile helpers of the generated-asm GEMM (gen/g2.py writes
// gemm_stripe itself): clear the f32 accumulator, and cast it to bf16 in
// place once per tile (round to nearest even, as the generated kernel's
// conversions).

#include <aie_api/aie.hpp>

extern "C" {

// c[0 .. n) = 0.0f; n is a multiple of 16.
void zero_c_f32(float *__restrict c, int n) {
  const aie::vector<float, 16> z = aie::zeros<float, 16>();
  for (int i = 0; i < n; i += 16)
    aie::store_v(c + i, z);
}

// d[i] = bf16(s[i]) for i in [0, n), n a multiple of 32. d may alias s: the
// bf16 store of a vector lands below the f32 loads still to come.
void c_f32_to_bf16(float *s, bfloat16 *d, int n) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < n; i += 32) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(s + i));
    aie::store_v(d + i, a.template to_vector<bfloat16>());
  }
}

} // extern "C"
