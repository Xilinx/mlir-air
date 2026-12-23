// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// rmsp8(x, w, out): weighted RMSNorm of 8 full rows (x [8][2048] bf16, in place) and their bfp16 GEMM-A slots:
//   ms = sum(x*x) / N in f32; rstd = bf16(1 / sqrt(ms + eps)); y = bf16(bf16(x * rstd) * w)   (as
//   weighted_rms_norm.py: f32 reduction, bf16 epilogue)
//   out = 32 K-tiles x 8 k-blocks of 72 B (bfp16ebs8 of the 8 x 8 block rows 0-7, columns kt*64 + k*8 ..), RNE,
//   pushed in [kt][k] order; the DMA puts each 72 B at its (m2, m1) slot of the GEMM A layout.
#include <aie_api/aie.hpp>

#ifndef RMSP_N
#define RMSP_N 2048
#endif

extern "C" {
void rmsp8(bfloat16 *__restrict x, bfloat16 *__restrict w, bfp16ebs8 *out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  constexpr int N = RMSP_N;
  for (int r = 0; r < 8; r++) {
    bfloat16 *row = x + r * N;
    aie::accum<accfloat, 64> acc = aie::zeros<accfloat, 64>();
    for (int c = 0; c < N; c += 64) {
      aie::vector<bfloat16, 64> v = aie::load_v<64>(row + c);
      acc = aie::mac(acc, v, v);
    }
    float ms = aie::reduce_add(acc.to_vector<float>()) * (1.0f / N) + 1e-5f;
    aie::vector<float, 16> rv = aie::invsqrt(aie::broadcast<float, 16>(ms));
    bfloat16 rstd = (bfloat16)rv[0];
    aie::vector<bfloat16, 64> rb = aie::broadcast<bfloat16, 64>(rstd);
    for (int c = 0; c < N; c += 64) {
      aie::vector<bfloat16, 64> t = aie::mul(aie::load_v<64>(row + c), rb).to_vector<bfloat16>();
      aie::store_v(row + c, aie::mul(t, aie::load_v<64>(w + c)).to_vector<bfloat16>());
    }
  }
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o(out);
  for (int kt = 0; kt < N / 64; kt++)
    for (int k1 = 0; k1 < 8; k1++) {
      const bfloat16 *p = x + kt * 64 + k1 * 8;
      aie::vector<bfloat16, 64> v =
          aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + N), aie::load_v<8>(p + 2 * N), aie::load_v<8>(p + 3 * N),
                      aie::load_v<8>(p + 4 * N), aie::load_v<8>(p + 5 * N), aie::load_v<8>(p + 6 * N),
                      aie::load_v<8>(p + 7 * N));
      o.push(aie::accum<accfloat, 64>(v).template to_vector<bfp16ebs8>());
    }
}
}
