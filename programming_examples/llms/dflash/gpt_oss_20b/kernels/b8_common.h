// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Pieces shared by the 8-row block kernels: bfp16 tile types, the matmul
// step, the nibble unpack of a weight block, and bf16 vector math.

#pragma once

#include <aie_api/aie.hpp>
#include <cstdint>

namespace b8 {

using bf16 = bfloat16;
using BV = aie::block_vector<bfp16ebs8, 64>;
using ACC = aie::accum<accfloat, 64>;
using VB = aie::vector<bf16, 64>;
using BS = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;

// mantissas m with exponent byte 133 stand for m exactly
constexpr int EXP_ONE = 133;
constexpr int EXP1 = 0x85858585;
constexpr int NT = 4; // row tiles of 8 in a 32-row block
// x of one column block as two bfp16 limbs, x ~ hi + lo: the hi tiles, then
// the lo tiles (the bfp16 of x - hi)
constexpr int X_TILES = 16, X_LIMB = X_TILES * 72;

// out[token][row] += sum_k a[token][k] b[row][k]
inline ACC mma(ACC c, BV a, BV b) {
  return ACC(::mac_8x8_8x8T_conf(a, b, c, 0, 0, 0));
}

// 64 bytes of a stripe (8 columns x 16 rows, column-major, low nibble first)
// -> its two row tiles as [row][column] int8, rows 0-7 and 8-15
inline void stripe_tiles(aie::vector<int8, 128> u, aie::vector<int8, 64> &lo,
                         aie::vector<int8, 64> &hi) {
  lo = aie::transpose(aie::filter_even(u, 8), 8, 8);
  hi = aie::transpose(aie::filter_odd(u, 8), 8, 8);
}

inline aie::vector<int8, 128> unpack64(const uint8_t *q) {
  return aie::vector_cast<int8>(
      aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(q))));
}

// lane r * 8 + c is v[c]
inline VB cols8(aie::vector<bf16, 8> v) {
  aie::vector<bf16, 16> b = aie::concat(v, v);
  aie::vector<bf16, 32> c = aie::concat(b, b);
  return aie::concat(c, c);
}

// a float32 accumulator as two bf16 limbs
inline void limbs(ACC a, VB &hi, VB &lo) {
  hi = a.template to_vector<bf16>();
  lo = aie::msc(a, hi, bf16(1.0f)).template to_vector<bf16>();
}

// exp(x) for x in [-87, 88] with bf16 MACs only: 2^n 2^(y - n), y = x
// log2(e). Expects round-to-nearest-even.
template <unsigned N>
inline aie::vector<bf16, N> exp_bf16(aie::vector<bf16, N> x) {
  constexpr float log2e_hi = 1.4453125f, log2e_lo = -0.00262451171875f;
  constexpr float round_bias = 12582912.0f;
  const auto ones = aie::broadcast<bf16, N>(1.0f);
  aie::accum<accfloat, N> biased = aie::mul(x, (bf16)log2e_hi);
  biased = aie::mac(biased, x, (bf16)log2e_lo);
  biased = aie::mac(biased, ones, (bf16)round_bias);
  aie::vector<int16, N> n = aie::filter_even(
      biased.template to_vector<float>().template cast_to<int16>());
  aie::accum<accfloat, N> minus_r = aie::mac(biased, ones, (bf16)-round_bias);
  minus_r = aie::msc(minus_r, x, (bf16)log2e_hi);
  minus_r = aie::msc(minus_r, x, (bf16)log2e_lo);
  aie::vector<bf16, N> r = minus_r.template to_vector<bf16>();
  aie::vector<bf16, N> r2 = aie::mul(r, r).template to_vector<bf16>();
  aie::vector<bf16, N> r3 = aie::mul(r2, r).template to_vector<bf16>();
  aie::accum<accfloat, N> p = aie::mul(r, (bf16)-0.69140625f);
  p = aie::mac(p, ones, (bf16)1.0f);
  p = aie::mac(p, r2, (bf16)0.2421875f);
  p = aie::msc(p, r3, (bf16)0.054931640625f);
  aie::vector<int16, N> bits =
      aie::add(p.template to_vector<bf16>().template cast_to<int16>(),
               aie::upshift(n, 7));
  return bits.template cast_to<bf16>();
}

// 1 / d for d in [1, 2^80], bf16: a bit-level first guess, then two Newton
// steps r += r (1 - d r)
template <unsigned N>
inline aie::vector<bf16, N> recip_bf16(aie::vector<bf16, N> d) {
  const auto ones = aie::broadcast<bf16, N>(1.0f);
  aie::vector<int16, N> guess =
      aie::sub(aie::broadcast<int16, N>(0x7EF3), d.template cast_to<int16>());
  aie::vector<bf16, N> r = guess.template cast_to<bf16>();
  for (int i = 0; i < 2; i++) {
    aie::accum<accfloat, N> e = aie::mul(ones, ones);
    e = aie::msc(e, d, r);
    aie::vector<bf16, N> eb = e.template to_vector<bf16>();
    aie::accum<accfloat, N> rr = aie::mul(r, ones);
    rr = aie::mac(rr, r, eb);
    r = rr.template to_vector<bf16>();
  }
  return r;
}

} // namespace b8
