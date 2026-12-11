// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The row-split GEMM's kernels (device.py _gemm_rs): a core owns up to 8
// groups of 16 rows by a 64-column panel, so every dequantized K step serves
// all its rows, and it dequantizes only half of each K step: the other half
// is its partner core's, read in place from the partner's shared L1 buffer.
// gemm_bfp16.cc's K step at DIM_M = 16, its Q4_K dequant, and a native Q8_0
// dequant. acc is groups [g][TN/8][2][8][8] f32.
// Built with -DDIM_M=16 -DDIM_N=64 -DDIM_K=128 -DGEMM_Q4K.

#include "../../../../matrix_multiplication/bf16_in_fp32_out/sigmoid_aie2p.h"
#include "gemm_bfp16.cc"

static_assert(DIM_M == 16 && DIM_N == 64 && DIM_K == 128, "16-row groups");
constexpr int RS_GRP = DIM_M * DIM_N; // floats of one row group
using RS_ACC32 = aie::accum<accfloat, 32>;

// One Q4_K packet (32 columns by 128 k, 64 tiles). Not inlined: inlined into
// its caller it compiles to markedly slower code.
extern "C" __attribute__((noinline)) void rs_half(uint8_t *__restrict b,
                                                  uint8_t *__restrict out) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> os((bfp16ebs8 *)out);
  dq4k_pair<0>(b, os);
  dq4k_pair<1>(b, os);
}

extern "C" {

// zero row groups 0 .. ng - 1
void rs_zero(float *acc, int32_t ng) {
  const aie::vector<float, 32> z = aie::zeros<float, 32>();
  for (int i = 0; i < ng * RS_GRP; i += 32)
    chess_prepare_for_pipelining aie::store_v(acc + i, z);
}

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

// This core's half of the K step in each of the trip's two step slots, and
// its partner's (set by rs_dq and rs_take).
static uint8_t *rs_own[2], *rs_their[2];

// This core's half of a K step -> its shared buffer s of slot `slot`. Q4_K
// (q8 0): its packet, b0 in slot 0 and b1 in slot 1 (a trip is two K steps);
// Q8_0: its two column pairs, b0 and b1, in slot 0 (a trip is one K step;
// slot 1 does nothing). The core reads s as its own half until its next write
// of the slot: the partner never writes s, and that write waits for the
// partner to have taken this one.
void rs_dq(uint8_t *b0, uint8_t *b1, uint8_t *s, int32_t slot, int32_t q8) {
  if (q8) {
    if (slot == 0) {
      rs_dq8(b0, s, 0);
      rs_dq8(b1, s, 1);
    }
  } else {
    rs_half(slot ? b1 : b0, s);
  }
  rs_own[slot] = s;
}

// The partner's half of slot `slot`, read in place by rs_mm. AIR brackets
// this call with the buffer's consumer locks; the partner rewrites it only
// after taking this core's next half of the slot, two K steps on, by which
// time this core is done with it. d: unused, the call's last memref, so that
// AIR counts s as read.
void rs_take(uint8_t *s, uint8_t *d, int32_t slot) { rs_their[slot] = s; }

// row group g + off += A B over the K step of slot `slot`: B's column pairs
// 0, 1 are core h = 0's half, 2, 3 core h = 1's
void rs_mm(uint8_t *a, float *acc, int32_t g, int32_t off, int32_t h,
           int32_t slot) {
  constexpr int KB = DIM_K / 8, MB = DIM_M / 8, NB = DIM_N / 8,
                BB = 2 * 72 * KB;
  const uint8_t *lo = h ? rs_their[slot] : rs_own[slot];
  const uint8_t *hi = h ? rs_own[slot] : rs_their[slot];
  float *ag = acc + (g + off) * RS_GRP;
  for (int z = 0; z < MB; z += 2)
    for (int j = 0; j < NB; j += 2)
      chess_prepare_for_pipelining {
        float *c00 = ag + (j * MB + z) * 64, *c10 = c00 + 64;
        float *c01 = c00 + MB * 64, *c11 = c01 + 64;
        ACC C00, C01, C10, C11;
        C00.from_vector(aie::load_v<64>(c00));
        C01.from_vector(aie::load_v<64>(c01));
        C10.from_vector(aie::load_v<64>(c10));
        C11.from_vector(aie::load_v<64>(c11));
        BS as((const bfp16ebs8 *)a);
        const int p = j / 2;
        BS bs((const bfp16ebs8 *)((p < 2 ? lo : hi) + (p % 2) * BB));
#pragma clang loop unroll_count(4)
        for (int k = 0; k < KB; k++) {
          BV A0, A1, B0, B1;
          as >> A0 >> A1;
          bs >> B0 >> B1;
          C00 = mma(C00, A0, B0);
          C01 = mma(C01, A0, B1);
          C10 = mma(C10, A1, B0);
          C11 = mma(C11, A1, B1);
        }
        aie::store_v(c00, C00.template to_vector<float>());
        aie::store_v(c01, C01.template to_vector<float>());
        aie::store_v(c10, C10.template to_vector<float>());
        aie::store_v(c11, C11.template to_vector<float>());
      }
}

// an A tile of a round with no panel of this column: taken, not used
void rs_skip(uint8_t *a) {}

// The GLU of row group g, as the down GEMM's A: the 64-column panel is 32
// channels' up (columns 0 .. 31) then their gate (32 .. 63) (the gate | up
// weights' panels are laid out so), y = up SiLU(gate) in bfp16, the 16
// rows x 32 k of A tile [k block][row block][8 rows x 8 k] (576 bytes).
// out goes out through the C put's transpose (bf16 [TN/8][2][8][8] ->
// [2][8][TN/8][8]), so the 576 bytes are written where it puts them first:
// 16-byte piece t of the stream is out's bf16 (t % 8) 128 + (t / 8) 8.
static void rs_glu(const float *acc, bfloat16 *out) {
  constexpr int MB = DIM_M / 8;
  alignas(32) uint8_t y[576];
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> os((bfp16ebs8 *)y);
  for (int j = 0; j < 4; j++)
    for (int z = 0; z < MB; z++) {
      const float *u = acc + (j * MB + z) * 64, *g = u + 4 * MB * 64;
      RS_ACC32 a;
      // SiLU(gate) = gate sigmoid(gate), rounded to bf16 as the
      // f32_to_bf16_silu_mn drain's
      aie::vector<bfloat16, 32> g0, g1, s0, s1;
      a.from_vector(aie::load_v<32>(g));
      g0 = a.template to_vector<bfloat16>();
      a.from_vector(aie::load_v<32>(g + 32));
      g1 = a.template to_vector<bfloat16>();
      s0 = aie::mul(g0, sigmoid_bf16<32>(g0)).template to_vector<bfloat16>();
      s1 = aie::mul(g1, sigmoid_bf16<32>(g1)).template to_vector<bfloat16>();
      a.from_vector(aie::load_v<32>(u));
      aie::vector<bfloat16, 32> u0 = a.template to_vector<bfloat16>();
      a.from_vector(aie::load_v<32>(u + 32));
      aie::vector<bfloat16, 32> u1 = a.template to_vector<bfloat16>();
      ACC p;
      p.from_vector(aie::concat(aie::mul(u0, s0).template to_vector<float>(),
                                aie::mul(u1, s1).template to_vector<float>()));
      os << p.template to_vector<bfp16ebs8>();
    }
  uint8_t *o = (uint8_t *)out;
  for (int t = 0; t < 36; t++)
    aie::store_v(o + 2 * ((t % 8) * 128 + (t / 8) * 8),
                 aie::load_v<16>(y + 16 * t));
}

// row group g -> out: bf16, in acc's [TN/8][2][8][8] order; with glu, its
// GLU as the down GEMM's A (rs_glu)
void rs_cast(float *acc, bfloat16 *out, int32_t g, int32_t glu) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *s = acc + g * RS_GRP;
  if (glu) {
    rs_glu(s, out);
    return;
  }
  for (int i = 0; i < RS_GRP; i += 32)
    chess_prepare_for_pipelining {
      RS_ACC32 v;
      v.from_vector(aie::load_v<32>(s + i));
      aie::store_v(out + i, v.template to_vector<bfloat16>());
    }
}
}
