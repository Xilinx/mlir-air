// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// pack_kv.cc: 8 rows (keys) x 64 (head dim) bf16 of one head -> the generated gemm's bfp16 B operand
// tiles that the bfp16 flash attention reads straight from DDR:
//   pack_k8 : K as B of S = Q K^T: 8 tiles (d block k1 = 0..7), tile = [key r0 8][d 8], groups of 8 along d
//   pack_vt8: V^T as B of O = P V: 8 tiles (d block db = 0..7), tile = [d 8][key 8], groups of 8 along the keys
// Each tile is 72 B (8 shared exponents + 64 mantissas, the AIE-API bfp16ebs8 push); the caller's DMA scatters them
// into the 4608 B operand of the 64-key block. Round to nearest even (the hardware conversion).
#include <aie_api/aie.hpp>

namespace {
inline aie::vector<bfloat16, 64> gather(const bfloat16 *in, int c) {  // rows 0..7, columns c..c+7
  return aie::concat(aie::load_v<8>(in + c), aie::load_v<8>(in + 64 + c), aie::load_v<8>(in + 128 + c),
                     aie::load_v<8>(in + 192 + c), aie::load_v<8>(in + 256 + c), aie::load_v<8>(in + 320 + c),
                     aie::load_v<8>(in + 384 + c), aie::load_v<8>(in + 448 + c));
}
}  // namespace

extern "C" {
void pack_k8(bfloat16 *__restrict in, bfloat16 *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)out);
#pragma clang loop unroll(full)
  for (int k1 = 0; k1 < 8; k1++)
    o.push(aie::accum<accfloat, 64>(gather(in, k1 * 8)).template to_vector<bfp16ebs8>());
}

void pack_vt8(bfloat16 *__restrict in, bfloat16 *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)out);
#pragma clang loop unroll(full)
  for (int db = 0; db < 8; db++)
    o.push(aie::accum<accfloat, 64>(aie::transpose(gather(in, db * 8), 8, 8)).template to_vector<bfp16ebs8>());
}
}

// whole 64-key blocks: in [64 keys][64 d] bf16 -> out = the 4608 B operand, slots (ri 4, k1 8, r1 2) in order
extern "C" {
void pack_k64(bfloat16 *__restrict in, bfloat16 *__restrict out) {  // B of S = Q K^T: rows = key, k = d
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)out);
  for (int ri = 0; ri < 4; ri++)
#pragma clang loop unroll(full)
    for (int k1 = 0; k1 < 8; k1++)
#pragma clang loop unroll(full)
      for (int r1 = 0; r1 < 2; r1++)
        o.push(aie::accum<accfloat, 64>(gather(in + (ri * 16 + r1 * 8) * 64, k1 * 8)).template to_vector<bfp16ebs8>());
}

void pack_vt64(bfloat16 *__restrict in, bfloat16 *__restrict out) {  // B of O = P V: rows = d, k = key (V^T)
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)out);
  for (int ri = 0; ri < 4; ri++)
#pragma clang loop unroll(full)
    for (int k1 = 0; k1 < 8; k1++)
#pragma clang loop unroll(full)
      for (int r1 = 0; r1 < 2; r1++)
        o.push(aie::accum<accfloat, 64>(aie::transpose(gather(in + k1 * 8 * 64, ri * 16 + r1 * 8), 8, 8))
                   .template to_vector<bfp16ebs8>());
}
}

// RoPE (llms/ half-split) of a 64-row x 64 block: out = [x1 c - x2 s | x1 s + x2 c], lut rows [c | s]; f32 products,
// one rounding (as rope_halfsplit.rope_rotate: mul then msc / mac)
extern "C" {
void rope64(bfloat16 *__restrict in, bfloat16 *__restrict lut, bfloat16 *__restrict out) {
#ifdef ROPE_RNE
  aie::set_rounding(aie::rounding_mode::conv_even);
#endif
  for (int r = 0; r < 64; r++) {
    aie::vector<bfloat16, 32> x1 = aie::load_v<32>(in + r * 64), x2 = aie::load_v<32>(in + r * 64 + 32);
    aie::vector<bfloat16, 32> c = aie::load_v<32>(lut + r * 64), s = aie::load_v<32>(lut + r * 64 + 32);
    aie::accum<accfloat, 32> a = aie::mul(x1, c);
    a = aie::msc(a, x2, s);
    aie::store_v(out + r * 64, a.template to_vector<bfloat16>());
    aie::accum<accfloat, 32> b = aie::mul(x1, s);
    b = aie::mac(b, x2, c);
    aie::store_v(out + r * 64 + 32, b.template to_vector<bfloat16>());
  }
}

void rope_pack_k64(bfloat16 *__restrict in, bfloat16 *__restrict lut, bfloat16 *__restrict out,
                   bfloat16 *__restrict pk) {
  rope64(in, lut, out);
  pack_k64(out, pk);
}
}

extern "C" {
void pack_vt64c(bfloat16 *__restrict in, bfloat16 *__restrict out, bfloat16 *__restrict pk) {  // V: copy + pack V^T
  for (int i = 0; i < 64 * 64; i += 64)
    aie::store_v(out + i, aie::load_v<64>(in + i));
  pack_vt64(in, pk);
}
}

// Q for the bfp16 flash attention: RoPE, then the gemm's A operand of Q x log2e(/sqrt 64): slots (mi 4, k 8, m1 2) hold rows
// (m1 * 4 + mi) * 8 ..
extern "C" {
void rope_pack_q64(bfloat16 *__restrict in, bfloat16 *__restrict lut, bfloat16 *__restrict tmp,
                   bfloat16 *__restrict pk) {
  rope64(in, lut, tmp);
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<bfloat16, 64> l2 = aie::broadcast<bfloat16, 64>((bfloat16)(1.44269504089 / 8.0));
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)pk);
  for (int mi = 0; mi < 4; mi++)
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++)
#pragma clang loop unroll(full)
      for (int m1 = 0; m1 < 2; m1++)
        o.push(aie::mul(gather(tmp + (m1 * 4 + mi) * 8 * 64, k * 8), l2).template to_vector<bfp16ebs8>());
}
}
