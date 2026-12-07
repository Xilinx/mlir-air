// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// One MXFP4 expert block of the GPT-OSS bundle (32 rows x 128 columns, 2560
// bytes, as FastFlowLM stores it) against 8 token rows, and the clamped
// SwiGLU of a gate and up row block.
//
// Block: e8m0 scale [4 groups][32 rows]; bytes 128..191 of column block 0
//   hold the 32 row biases (bf16); nibbles from byte 512 as [2 stripes]
//   [64 byte columns][16 bytes], bytes 0-7 of a byte column holding element
//   column 2c and bytes 8-15 column 2c + 1, each byte rows 2k (low) and
//   2k + 1 (high) of its stripe.
//
// An e2m1 code is decoded to twice its value, an exact int8, and the row's
// scale 2^(e - 127) / 2 becomes the bfp16 exponent of that row in the weight
// tile, so the matmul applies the scale exactly and the block needs no fold.
// x:   bfp16 tiles [2 limbs][16 col tiles][8 tokens][9 bytes], x ~ hi + lo
// acc: f32 [4 row tiles][8 tokens][8 rows]

#include "b8_common.h"

namespace {

using namespace b8;

constexpr int ROWS = 32, GROUPS = 4;
constexpr int BIAS_OFF = 128;
constexpr int NIB_OFF = 512;
constexpr int STRIPE = 64 * 16;
// exponent byte of mantissa 2v for value v at scale 2^(e - 127)
constexpr uint32_t EXP_SHIFT = 0x05050505u; // EXP_ONE - 128, per byte

// e2m1 codes (0..15) -> 2 x value: 0 1 2 3 4 6 8 12, negated for codes >= 8
inline aie::vector<int8, 128> e2m1x2(aie::vector<int8, 128> c) {
  aie::vector<int8, 128> m = aie::bit_and((int8)7, c);
  aie::vector<int8, 128> v = m;
  v = aie::select(v, aie::broadcast<int8, 128>(6), aie::eq(m, (int8)5));
  v = aie::select(v, aie::broadcast<int8, 128>(8), aie::eq(m, (int8)6));
  v = aie::select(v, aie::broadcast<int8, 128>(12), aie::eq(m, (int8)7));
  return aie::select(v, aie::neg(v), aie::ge(c, (int8)8));
}

// the exponent bytes of 8 rows from their e8m0 scales
inline v2int32 row_exponents(const uint8_t *e) {
  const uint32_t *w = (const uint32_t *)e;
  v2int32 r = {(int)(w[0] + EXP_SHIFT), (int)(w[1] + EXP_SHIFT)};
  return r;
}

// One stripe: row tiles 2S and 2S + 1, every group, into acc
template <int S>
inline void stripe(const uint8_t *x, const uint8_t *w, float *acc) {
  BS xa((const bfp16ebs8 *)x), xl((const bfp16ebs8 *)(x + X_LIMB));
  const uint8_t *q = w + NIB_OFF + S * STRIPE;
  ACC pa, pb;
  pa.from_vector(aie::load_v<64>(acc + 2 * S * 64));
  pb.from_vector(aie::load_v<64>(acc + (2 * S + 1) * 64));
  for (int g = 0; g < GROUPS; g++)
    chess_prepare_for_pipelining {
      const v2int32 ea = row_exponents(w + g * ROWS + 16 * S);
      const v2int32 eb = row_exponents(w + g * ROWS + 16 * S + 8);
#pragma clang loop unroll(full)
      for (int k = 0; k < 4; k++) {
        aie::vector<int8, 64> lo, hi;
        stripe_tiles(e2m1x2(unpack64(q)), lo, hi);
        q += 64;
        BV A, Al;
        xa >> A;
        xl >> Al;
        v64bfp16ebs8 vl = {lo, ea}, vh = {hi, eb};
        pa = mma(mma(pa, A, BV(vl)), Al, BV(vl));
        pb = mma(mma(pb, A, BV(vh)), Al, BV(vh));
      }
    }
  aie::store_v(acc + 2 * S * 64, pa.template to_vector<float>());
  aie::store_v(acc + (2 * S + 1) * 64, pb.template to_vector<float>());
}

} // namespace

extern "C" {

void mx_b8_zero(float *__restrict acc) {
  for (int i = 0; i < NT * 64; i += 32)
    aie::store_v(acc + i, aie::zeros<float, 32>());
}

// acc += the block applied to x; column block 0 also adds the row biases
void mx_b8_block(uint8_t *__restrict x, uint8_t *__restrict w,
                 float *__restrict acc, int32_t cb) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  if (cb == 0) {
    const bf16 *bias = (const bf16 *)(w + BIAS_OFF);
    for (int j = 0; j < NT; j++) {
      ACC a;
      a.from_vector(aie::load_v<64>(acc + j * 64));
      a = aie::mac(a, cols8(aie::load_v<8>(bias + 8 * j)),
                   aie::broadcast<bf16, 64>(1.0f));
      aie::store_v(acc + j * 64, a.template to_vector<float>());
    }
  }
  stripe<0>(x, w, acc);
  stripe<1>(x, w, acc);
}

// a gate and up block pair, as the expert's row groups 2i and 2i + 1
// store it for one core: gate += its block, up += the next
void mx_b8_block2(uint8_t *__restrict x, uint8_t *__restrict w,
                  float *__restrict gate, float *__restrict up, int32_t cb) {
  mx_b8_block(x, w, gate, cb);
  mx_b8_block(x, w + 2560, up, cb);
}

// y[token][32 rows] = acc, float32: rounding the outputs to bf16 costs
// GPT-OSS more than its matmuls do
void mx_b8_flush(float *__restrict acc, float *__restrict y) {
  for (int t = 0; t < 8; t++)
    for (int j = 0; j < NT; j++)
      aie::store_v(y + t * 32 + j * 8, aie::load_v<8>(acc + (j * 8 + t) * 8));
}

// y[token][32 rows] = (clamp(up, -7, 7) + 1) * g * sigmoid(1.702 g),
// g = min(gate, 7), bf16; gate and up are acc layouts
void mx_b8_glu(float *__restrict gate, float *__restrict up,
               bf16 *__restrict y) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
  for (int t = 0; t < 8; t++) {
    // token t's 32 rows, row tile by row tile
    aie::vector<float, 32> gf, uf;
    gf = aie::concat(aie::concat(aie::load_v<8>(gate + t * 8),
                                 aie::load_v<8>(gate + (8 + t) * 8)),
                     aie::concat(aie::load_v<8>(gate + (16 + t) * 8),
                                 aie::load_v<8>(gate + (24 + t) * 8)));
    uf = aie::concat(aie::concat(aie::load_v<8>(up + t * 8),
                                 aie::load_v<8>(up + (8 + t) * 8)),
                     aie::concat(aie::load_v<8>(up + (16 + t) * 8),
                                 aie::load_v<8>(up + (24 + t) * 8)));
    aie::accum<accfloat, 32> ga, ua;
    ga.from_vector(gf);
    ua.from_vector(uf);
    aie::vector<bf16, 32> gv =
        aie::min(ga.template to_vector<bf16>(), aie::broadcast<bf16, 32>(7.0f));
    aie::vector<bf16, 32> uv = aie::max(
        aie::min(ua.template to_vector<bf16>(), aie::broadcast<bf16, 32>(7.0f)),
        aie::broadcast<bf16, 32>(-7.0f));
    // exp(-1.702 g), 1.702 as two bf16 limbs, the argument kept inside the
    // exp's range
    aie::accum<accfloat, 32> za = aie::mul(gv, (bf16)-1.703125f);
    za = aie::mac(za, gv, (bf16)0.001125f);
    aie::vector<bf16, 32> z = aie::min(za.template to_vector<bf16>(),
                                       aie::broadcast<bf16, 32>(80.0f));
    aie::accum<accfloat, 32> d = aie::mul(exp_bf16(z), ones);
    d = aie::mac(d, ones, ones);
    aie::vector<bf16, 32> sig = recip_bf16(d.template to_vector<bf16>());
    aie::accum<accfloat, 32> u1 = aie::mul(uv, ones);
    u1 = aie::mac(u1, ones, ones);
    aie::vector<bf16, 32> act = aie::mul(gv, sig).template to_vector<bf16>();
    aie::store_v(y + t * 32, aie::mul(act, u1.template to_vector<bf16>())
                                 .template to_vector<bf16>());
  }
}

} // extern "C"
