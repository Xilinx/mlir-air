// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The pre core of an attention pair in drafter_npu.py (the GPT-OSS drafters):
// attn16pre's core with Qwen3's per-head q_norm / k_norm between the bias and
// RoPE. It takes the pair's QKV rows from the projection array and the blob,
// and gives each of the pair's two attention cores (KV heads 2p, 2p + 1) its
// q tiles and its 8 new K/V rows.
//
//   dpre_blob  a pair's blob unit, bf16 [2 heads][RWS | LB]: RWS = cos hi,
//              sin hi, cos lo, sin lo, each [8 tokens][32]; LB = q bias
//              [8][64], k bias hi, lo, v bias hi, lo [64], sinks [8], 8
//              zeros, 16 zeros, q_norm [64], k_norm [64]
//   dpre_feed  one 1 KB piece of the pair's QKV rows (attn16pre's pre_feed)
//   dpre_head  head cnt[1]: q tiles into qb (bias, q_norm, RoPE at P + t,
//              1/8); k + bk, k_norm, RoPE, and v + bv as bf16 rows into kn,
//              then its sinks
//
// The norm follows the reference's rounding: x = bf16(proj + bias), x
// rsqrt(mean(x^2) + eps) to bf16 (rsqrt as two bf16 limbs), times the weight
// to bf16; RoPE then rounds once.
//
// st, bf16: [RW + 1024 j] cos hi | sin hi | q bias j | [LO] cos lo | sin lo |
//   [B + BSTR j] k bias hi, lo, v bias hi, lo, sinks, zeros, q_norm, k_norm
//   (3392 bf16)

#define att_q static att_q_unused
#define att_init static att_init_unused
#define att_blk static att_blk_unused
#define att_fin static att_fin_unused
#include "attn_b8.cc"
#undef att_q
#undef att_init
#undef att_blk
#undef att_fin

#define GLUE __attribute__((minsize))

namespace {

// every part 64-byte aligned, as the vector loads need
constexpr int RW = 0, LO = 2048, B = 2560, BSTR = 416;
constexpr int QN = 288, KN_ = 352; // offsets of the norms in a head's LB part
constexpr float EPS = 1e-5f;
enum { C_PIECE, C_HEAD, C_UNIT };

inline void copy_bf(bf16 *d, const bf16 *s, int n) {
  for (int i = 0; i < n; i += 16)
    aie::store_v(d + i, aie::load_v<16>(s + i));
}

// a float32 vector plus a bias given as two bf16 limbs, as an accumulator
inline aie::accum<accfloat, 32> biased(const float *x, const bf16 *bh,
                                       const bf16 *bl) {
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
  aie::accum<accfloat, 32> a;
  a.from_vector(aie::load_v<32>(x));
  a = aie::mac(a, aie::load_v<32>(bh), ones);
  return aie::mac(a, aie::load_v<32>(bl), ones);
}

// RMSNorm of one head's 64 values (a = dims 0-31, b = 32-63), in place
inline void head_norm(aie::vector<bf16, 32> &a, aie::vector<bf16, 32> &b,
                      const bf16 *w) {
  aie::accum<accfloat, 32> s = aie::mul(a, a);
  s = aie::mac(s, b, b);
  alignas(aie::vector_decl_align) float v[32];
  aie::store_v(v, s.template to_vector<float>());
  float m = 0;
  for (int i = 0; i < 32; i++)
    m += v[i];
  const float x = m * (1.0f / 64) + EPS;
  float r = aie::invsqrt(x);
  for (int i = 0; i < 2; i++)
    r = r * (1.5f - 0.5f * x * r * r);
  const bf16 rh = (bf16)r;
  const bf16 rl = (bf16)(r - (float)rh);
  aie::accum<accfloat, 32> na = aie::mul(a, rh);
  na = aie::mac(na, a, rl);
  aie::accum<accfloat, 32> nb = aie::mul(b, rh);
  nb = aie::mac(nb, b, rl);
  a = aie::mul(na.template to_vector<bf16>(), aie::load_v<32>(w))
          .template to_vector<bf16>();
  b = aie::mul(nb.template to_vector<bf16>(), aie::load_v<32>(w + 32))
          .template to_vector<bf16>();
}

// q tiles from the core's q rows: bias, q_norm, RoPE at P + t, then 1/8
// (exact); att_q's layout
inline void draft_q(const bf16 *qr, const bf16 *rw, const bf16 *qn,
                    uint8_t *qb) {
  alignas(aie::vector_decl_align) bf16 q[QH * DH];
  const BV ni = neg_identity();
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
  for (int t = 0; t < TOK; t++) {
    OS os((bfp16ebs8 *)(qb + t * QT));
    const auto cs = aie::load_v<32>(rw + COS + 32 * t);
    const auto sn = aie::load_v<32>(rw + SIN + 32 * t);
    for (int h = 0; h < QH; h++) {
      const bf16 *x = qr + (t * QH + h) * DH;
      const bf16 *bq = rw + BQ + h * DH;
      aie::accum<accfloat, 32> a0 = aie::mul(aie::load_v<32>(x), ones);
      a0 = aie::mac(a0, aie::load_v<32>(bq), ones);
      aie::accum<accfloat, 32> b0 = aie::mul(aie::load_v<32>(x + 32), ones);
      b0 = aie::mac(b0, aie::load_v<32>(bq + 32), ones);
      aie::vector<bf16, 32> a = a0.template to_vector<bf16>();
      aie::vector<bf16, 32> c = b0.template to_vector<bf16>();
      head_norm(a, c, qn);
      aie::accum<accfloat, 32> lo = aie::mul(a, cs);
      lo = aie::msc(lo, c, sn);
      aie::accum<accfloat, 32> hi = aie::mul(c, cs);
      hi = aie::mac(hi, a, sn);
      aie::store_v(q + h * DH,
                   aie::mul(lo.template to_vector<bf16>(), (bf16)0.125f)
                       .template to_vector<bf16>());
      aie::store_v(q + h * DH + 32,
                   aie::mul(hi.template to_vector<bf16>(), (bf16)0.125f)
                       .template to_vector<bf16>());
    }
    for (int d = 0; d < DT; d++) {
      alignas(aie::vector_decl_align) bf16 tile[64];
      for (int h = 0; h < QH; h++)
        aie::store_v(tile + h * 8, aie::load_v<8>(q + h * DH + d * 8));
      put_tile2(os, os, ni, aie::load_v<64>(tile));
    }
  }
}

} // namespace

extern "C" {

GLUE void dpre_init(int32_t *__restrict cnt) {
  cnt[C_PIECE] = 0;
  cnt[C_HEAD] = 0;
  cnt[C_UNIT] = 0;
}

// the blobs of all four pairs pass by in 2 KB quarters, [pair][head j][RWS
// | LB]; the core keeps pair p's
GLUE void dpre_blob(bf16 *__restrict u, bf16 *__restrict st,
                    int32_t *__restrict cnt, int32_t p) {
  const int q = cnt[C_UNIT]++;
  if (q / 4 != p)
    return;
  const int j = (q % 4) / 2;
  if (q % 2 == 0) {
    copy_bf(st + RW + 1024 * j, u, 512); // cos hi | sin hi
    copy_bf(st + LO, u + 512, 512);      // cos lo | sin lo
  } else {
    copy_bf(st + RW + 1024 * j + 512, u, 512); // q bias
    copy_bf(st + B + BSTR * j, u + 512, BSTR); // biases' limbs, sinks, norms
  }
}

GLUE void dpre_feed(float *__restrict fb, bf16 *__restrict qr,
                    float *__restrict kv, int32_t *__restrict cnt) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int i = cnt[C_PIECE]++;
  if (i < 32) {
    bf16 *q = qr + (i / 16) * 4096 + (i % 16) * 32;
    for (int t = 0; t < 8; t++) {
      aie::accum<accfloat, 32> a;
      a.from_vector(aie::load_v<32>(fb + 32 * t));
      aie::store_v(q + t * 512, a.template to_vector<bf16>());
    }
    return;
  }
  const int rb = (i - 32) % 4;
  float *d = kv + (rb / 2) * 1024 + (i >= 36 ? 512 : 0) + (rb % 2) * 32;
  for (int t = 0; t < 8; t++)
    aie::store_v(d + 64 * t, aie::load_v<32>(fb + 32 * t));
}

void dpre_head(bf16 *__restrict qr, float *__restrict kv, bf16 *__restrict st,
               uint8_t *__restrict qb, bf16 *__restrict kn,
               int32_t *__restrict cnt) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int j = cnt[C_HEAD]++;
  const float *kr = kv + 1024 * j, *vr = kr + 512;
  const bf16 *bias = st + B + BSTR * j;
  const bf16 *ch = st + RW + 1024 * j, *sh = ch + 256;
  const bf16 *cl = st + LO, *sl = cl + 256;
  bf16 *vn = kn + 512;
  for (int t = 0; t < 8; t++) {
    aie::vector<bf16, 32> a =
        biased(kr + 64 * t, bias, bias + 64).template to_vector<bf16>();
    aie::vector<bf16, 32> b = biased(kr + 64 * t + 32, bias + 32, bias + 96)
                                  .template to_vector<bf16>();
    head_norm(a, b, bias + KN_);
    const auto c = aie::load_v<32>(ch + 32 * t),
               cc = aie::load_v<32>(cl + 32 * t);
    const auto n = aie::load_v<32>(sh + 32 * t),
               nn = aie::load_v<32>(sl + 32 * t);
    // a cos - b sin, b cos + a sin
    aie::accum<accfloat, 32> lo = aie::mul(a, c);
    lo = aie::mac(lo, a, cc);
    lo = aie::msc(lo, b, n);
    lo = aie::msc(lo, b, nn);
    aie::accum<accfloat, 32> hi = aie::mul(b, c);
    hi = aie::mac(hi, b, cc);
    hi = aie::mac(hi, a, n);
    hi = aie::mac(hi, a, nn);
    aie::store_v(kn + 64 * t, lo.template to_vector<bf16>());
    aie::store_v(kn + 64 * t + 32, hi.template to_vector<bf16>());
    for (int k = 0; k < 2; k++)
      aie::store_v(
          vn + 64 * t + 32 * k,
          biased(vr + 64 * t + 32 * k, bias + 128 + 32 * k, bias + 192 + 32 * k)
              .template to_vector<bf16>());
  }
  copy_bf(kn + 1024, bias + 256, 32);
  draft_q(qr + 4096 * j, st + RW + 1024 * j, bias + QN, qb);
}

} // extern "C"
