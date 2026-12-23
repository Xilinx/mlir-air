// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// swiglu_pack_c(c, out): epilogue of the gate|up GEMM. c is the core's f32 C tile (64 x 128, the generated kernel's
// layout [m1 2][m2 4][n2 8][n1 2][m0 8][n0 8], halves 4096 floats apart) whose columns 0..63 are gate and 64..127
// up (weights interleaved per 64 columns). Writes SiLU(gate) * up (64 x 64) as the down GEMM's packed bfp16 A strip,
// [m2][k1][m1][m0][k0] blocks of 72 B (4608 B), RNE. SiLU = x * 0.5 * (1 + tanh(x / 2)) with the native bf16 tanh
// (the llms/ silu_and_mul formula). May run in place (out == c): writes trail the reads.
#include <aie_api/aie.hpp>

extern "C" {
void swiglu_pack_c(float *__restrict c, bfp16ebs8 *out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o(out);
  for (int m2 = 0; m2 < 4; m2++)
    for (int k1 = 0; k1 < 8; k1++)
      for (int m1 = 0; m1 < 2; m1++) {
        const float *g = c + m1 * 4096 + ((m2 * 8 + k1 / 2) * 2 + k1 % 2) * 64;
        const float *u = g + 4 * 2 * 64;  // n2 + 4: the up half
        // bf16 math like the llms/ ops.silu (AIE2P has no native fp32 multiply: fp32 vector math costs ~4x)
        aie::vector<bfloat16, 64> gb = aie::accum<accfloat, 64>(aie::load_v<64>(g)).template to_vector<bfloat16>();
        aie::vector<bfloat16, 64> uh = aie::mul(aie::accum<accfloat, 64>(aie::load_v<64>(u)).template
                                                to_vector<bfloat16>(), bfloat16(0.5f)).template to_vector<bfloat16>();
        aie::vector<bfloat16, 64> t = aie::tanh<bfloat16>(aie::mul(gb, bfloat16(0.5f)).template to_vector<float>());
        aie::vector<bfloat16, 64> tp1 = aie::add(t, bfloat16(1.0f));
        aie::vector<bfloat16, 64> sil = aie::mul(gb, tp1).template to_vector<bfloat16>();  // 2 * SiLU(g)
        aie::accum<accfloat, 64> r = aie::mul(sil, uh);  // SiLU(g) * up
        o.push(r.template to_vector<bfp16ebs8>());
      }
}
}
