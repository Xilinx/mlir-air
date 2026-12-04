// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The pre core of an attention pair in kernel_tests/attn16.py: it takes the
// pair's QKV rows from the projection array and the blob, and gives each of
// the pair's two attention cores (KV heads 2p, 2p + 1) its q tiles (att_q,
// from attn_b8.cc, included unchanged) and its 8 new K/V rows.
//
//   pre_blob   a pair's blob unit, bf16 [2 heads][RWS | LB]: RWS = cos hi, sin
//   hi,
//              cos lo, sin lo, each [8 tokens][32]; LB = q bias [8][64], k
//              bias hi, lo, v bias hi, lo [64], sinks [8], 8 zeros
//   pre_feed   one 1 KB piece of the pair's QKV rows, float32 [8 tokens][32]:
//              pieces 0-31 the two heads' q (row groups of 128, row blocks
//              of 32), 32-35 k, 36-39 v (row blocks 0-1 head 0, 2-3 head 1)
//   pre_head   head cnt[1]: att_q into qb; k + bk, RoPE at P + t, v + bv as
//              bf16 rows into kn, then its sinks
//
// st, bf16: [RW + 1024 j] cos hi | sin hi | q bias j (att_q's rw) | [LO] cos
//   lo | sin lo | [B + 288 j] k bias hi, lo, v bias hi, lo, sinks j
// qr: bf16 [2 heads][8 tokens][8 q heads][64]; kv: float32 [2 heads][k, v]
//   [8][64]

#define att_q static att_q_impl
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

constexpr int RW = 0, LO = 2048, B = 2560;
enum { C_PIECE, C_HEAD, C_UNIT };

inline void copy_bf(bf16 *d, const bf16 *s, int n) {
  for (int i = 0; i < n; i += 32)
    aie::store_v(d + i, aie::load_v<32>(s + i));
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

inline void split(aie::accum<accfloat, 32> a, aie::vector<bf16, 32> &h,
                  aie::vector<bf16, 32> &l) {
  h = a.template to_vector<bf16>();
  l = aie::msc(a, h, (bf16)1.0f).template to_vector<bf16>();
}

} // namespace

extern "C" {

GLUE void pre_init(int32_t *__restrict cnt) {
  cnt[C_PIECE] = 0;
  cnt[C_HEAD] = 0;
  cnt[C_UNIT] = 0;
}

// the blobs of all four pairs pass by in 2 KB quarters, [pair][head j][RWS
// | LB]; the core keeps pair p's
GLUE void pre_blob(bf16 *__restrict u, bf16 *__restrict st,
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
    copy_bf(st + B + 288 * j, u + 512, 288);   // biases' limbs, sinks
  }
}

GLUE void pre_feed(float *__restrict fb, bf16 *__restrict qr,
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

GLUE void pre_head(bf16 *__restrict qr, float *__restrict kv,
                   bf16 *__restrict st, uint8_t *__restrict qb,
                   bf16 *__restrict kn, int32_t *__restrict cnt) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int j = cnt[C_HEAD]++;
  const float *kr = kv + 1024 * j, *vr = kr + 512;
  const bf16 *bias = st + B + 288 * j;
  const bf16 *ch = st + RW + 1024 * j, *sh = ch + 256;
  const bf16 *cl = st + LO, *sl = cl + 256;
  bf16 *vn = kn + 512;
  for (int t = 0; t < 8; t++) {
    aie::vector<bf16, 32> ah, al, bh, bl;
    split(biased(kr + 64 * t, bias, bias + 64), ah, al);
    split(biased(kr + 64 * t + 32, bias + 32, bias + 96), bh, bl);
    const auto c = aie::load_v<32>(ch + 32 * t),
               cc = aie::load_v<32>(cl + 32 * t);
    const auto n = aie::load_v<32>(sh + 32 * t),
               nn = aie::load_v<32>(sl + 32 * t);
    // a cos - b sin, b cos + a sin
    aie::accum<accfloat, 32> lo = aie::mul(ah, c);
    lo = aie::mac(lo, ah, cc);
    lo = aie::mac(lo, al, c);
    lo = aie::msc(lo, bh, n);
    lo = aie::msc(lo, bh, nn);
    lo = aie::msc(lo, bl, n);
    aie::accum<accfloat, 32> hi = aie::mul(bh, c);
    hi = aie::mac(hi, bh, cc);
    hi = aie::mac(hi, bl, c);
    hi = aie::mac(hi, ah, n);
    hi = aie::mac(hi, ah, nn);
    hi = aie::mac(hi, al, n);
    aie::store_v(kn + 64 * t, lo.template to_vector<bf16>());
    aie::store_v(kn + 64 * t + 32, hi.template to_vector<bf16>());
    for (int k = 0; k < 2; k++)
      aie::store_v(
          vn + 64 * t + 32 * k,
          biased(vr + 64 * t + 32 * k, bias + 128 + 32 * k, bias + 192 + 32 * k)
              .template to_vector<bf16>());
  }
  copy_bf(kn + 1024, bias + 256, 32);
  att_q_impl(qr + 4096 * j, st + RW + 1024 * j, qb);
}

} // extern "C"
