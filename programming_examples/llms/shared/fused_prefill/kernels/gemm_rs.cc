// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The row-split GEMM's kernels (device.py _gemm_rs): a core owns up to 8
// groups of 16 rows by a 64-column panel, so every dequantized K step serves
// all its rows. gemm_bfp16.cc's K step at DIM_M = 16, its Q4_K dequant, and a
// native Q8_0 dequant. acc is groups [g][TN/8][2][8][8] f32.
// Built with -DDIM_M=16 -DDIM_N=64 -DDIM_K=128 -DGEMM_Q4K.

#include "gemm_bfp16.cc"

static_assert(DIM_M == 16 && DIM_N == 64 && DIM_K == 128, "16-row groups");
constexpr int RS_GRP = DIM_M * DIM_N; // floats of one row group
using RS_ACC32 = aie::accum<accfloat, 32>;

extern "C" {

// zero row groups 0 .. ng - 1
void rs_zero(float *acc, int32_t ng) {
  const aie::vector<float, 32> z = aie::zeros<float, 32>();
  for (int i = 0; i < ng * RS_GRP; i += 32)
    chess_prepare_for_pipelining aie::store_v(acc + i, z);
}

// a K step of Q4_K weights, two packets (dq4k_bfp16)
void rs_dq4(uint8_t *b0, uint8_t *b1, uint8_t *out) { dq4k_bfp16(b0, b1, out); }

// One column pair (16 n) of a K step of Q8_0 weights, a packet of
//   int8 q[16 k blocks][2 column blocks][8 n][8 k]   2048 bytes
//   bf16 d[4 k groups][16 n]                          128 bytes
// -> B's column pair pr, w = d q rounded once to bfp16 (FastFlowLM's
// _Q8_bfp16).
void rs_dq8(uint8_t *b, uint8_t *out, int32_t pr) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> os(
      (bfp16ebs8 *)(out + pr * 2 * 72 * (DIM_K / 8)));
  const int8_t *q = (const int8_t *)b;
  const bfloat16 *d = (const bfloat16 *)(b + 2048);
  for (int g = 0; g < DIM_K / DQ_GROUP; g++) {
    aie::vector<bfloat16, 16> dv = aie::load_v<16>(d + 16 * g);
    VB s0 = rows8(dv.template extract<8>(0));
    VB s1 = rows8(dv.template extract<8>(1));
    for (int kb = 0; kb < DQ_GROUP / 8; kb++)
      chess_prepare_for_pipelining {
        const int8_t *t = q + (4 * g + kb) * 128;
        ACC a0, a1;
        a0.from_vector(aie::to_float(aie::load_v<64>(t), 0));
        a1.from_vector(aie::to_float(aie::load_v<64>(t + 64), 0));
        os << ACC(aie::mul(a0.template to_vector<bfloat16>(), s0))
                  .template to_vector<bfp16ebs8>();
        os << ACC(aie::mul(a1.template to_vector<bfloat16>(), s1))
                  .template to_vector<bfp16ebs8>();
      }
  }
}

// row group g += A B over the K step
void rs_mm(uint8_t *a, uint8_t *b, float *acc, int32_t g) {
  mm<DIM_K / 8, 2 * 72 * (DIM_K / 8)>((const char *)a, (const char *)b,
                                      acc + g * RS_GRP);
}

// row group g -> bf16, in acc's [TN/8][2][8][8] order
void rs_cast(float *acc, bfloat16 *out, int32_t g) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *s = acc + g * RS_GRP;
  for (int i = 0; i < RS_GRP; i += 32)
    chess_prepare_for_pipelining {
      RS_ACC32 v;
      v.from_vector(aie::load_v<32>(s + i));
      aie::store_v(out + i, v.template to_vector<bfloat16>());
    }
}
}
