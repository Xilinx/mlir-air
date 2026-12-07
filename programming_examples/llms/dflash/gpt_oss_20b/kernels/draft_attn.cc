// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The attention core of drafter_npu.py (the GPT-OSS drafters): attn16.cc's
// core, one KV head over the verified attn_b8 kernels (included, unchanged),
// but NON-CAUSAL: every one of the block's 8 rows at P .. P + 7 sees every
// key 0 .. P + 7 (the context, then the whole block). No window; the sinks
// the host gives are very negative, so they take no weight.
//
//   dra_setup  P into st
//   dra_init   att_init with the sinks after the new rows
//   dra_mark   the next block holds some of keys P .. P + 7 (st[S_TAIL])
//   dra_tail   the new rows into that block, and a copy of it for the cache
//   dra_blk    the block against all 8 rows, keys past P + 7 masked
//   dra_fin    att_fin
//   dra_perm, dra_touch  (the one-dispatch drafter, drafter_npu_fused.py)
//              layers24_attn.cc's a24_perm and a24_touch
//
// kn, bf16: new K rows [8][64] (after bias, k_norm and RoPE), V rows [8][64]
//   (after bias), then the head's sinks [8] and 8 zeros.

#define att_q static att_q_unused
#define att_init static att_init_impl
#define att_blk static att_blk_unused
#define att_fin static att_fin_impl
#include "attn_b8.cc"
#undef att_q
#undef att_init
#undef att_blk
#undef att_fin

#define GLUE __attribute__((minsize))

namespace {
enum { S_P, S_WIN, S_BLK, S_TAIL };
}

extern "C" {

GLUE void dra_setup(int32_t *__restrict st, int32_t pos) {
  st[S_P] = pos;
  st[S_WIN] = 0;
  st[S_BLK] = 0;
}

GLUE void dra_mark(int32_t *__restrict st) {
  st[S_TAIL] = st[S_BLK] >= st[S_P] / 16;
}

GLUE void dra_init(bf16 *__restrict kn, bf16 *__restrict m,
                   float *__restrict y) {
  att_init_impl(kn + 1024, m, y);
}

GLUE void dra_tail(bf16 *__restrict kvb, int32_t *__restrict st,
                   bf16 *__restrict kn, bf16 *__restrict w) {
  const int base = 16 * st[S_BLK];
  const bf16 *vn = kn + 512;
  for (int t = 0; t < 8; t++) {
    const int j = st[S_P] + t - base;
    if (j < 0 || j > 15)
      continue;
    for (int d = 0; d < 8; d++) {
      aie::store_v(kvb + d * 128 + j * 8, aie::load_v<8>(kn + 64 * t + 8 * d));
      aie::store_v(kvb + 1024 + (j / 8) * 512 + d * 64 + (j % 8) * 8,
                   aie::load_v<8>(vn + 64 * t + 8 * d));
    }
  }
  for (int i = 0; i < 2048; i += 32)
    aie::store_v(w + i, aie::load_v<32>(kvb + i));
}

// att_blk with every row's last key at P + 7
void dra_blk(uint8_t *__restrict qb, bf16 *__restrict kvb,
             uint8_t *__restrict kf, uint8_t *__restrict vf, bf16 *__restrict m,
             bf16 *__restrict s, float *__restrict y, int32_t *__restrict st) {
  (void)s;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int block = st[S_BLK]++;
  const int kbase = 16 * block;
  const bf16 *kb = kvb, *vb = kvb + 16 * DH;
  const int hi = st[S_P] + TOK - 1 - kbase;
  if (hi < 0)
    return;
  const BV ni = neg_identity();
  {
    OS os((bfp16ebs8 *)kf);
    for (int d = 0; d < DT; d++)
      for (int h = 0; h < 2; h++)
        put_tile2(os, os, ni, aie::load_v<64>(kb + d * 128 + h * 64));
  }
  // keys past P + 7 may hold anything: zero their values
  v_tiles(vb, vf, hi, ni);
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 ov = {aie::broadcast<int8, 64>(1), ex};
  const BV ones(ov);
  if (hi >= 15) {
    for (int t = 0; t < TOK; t++)
      token_step<false>(qb + t * QT, kf, vf, m + t * 16, y + t * YT, ni, ones,
                        0, 0);
  } else {
    const uint32_t ml = half_bits(-16, hi, 0), mr = half_bits(-16, hi, 1);
    for (int t = 0; t < TOK; t++)
      token_step<true>(qb + t * QT, kf, vf, m + t * 16, y + t * YT, ni, ones,
                       ml, mr);
  }
}

void dra_fin(float *__restrict y, bf16 *__restrict m, bf16 *__restrict kn,
             int32_t *__restrict ot) {
  att_fin_impl(y, m, kn + 1024, (uint8_t *)ot);
}

// the spare memtile writes each h-path chunk [4 cores][2 limbs][288 B] into
// its buffer as [2 limbs][4 cores][288 B]; o chunks are [2 limbs][4
// quarters][288 B], so they go out as [quarter][limb]: the 4 chunks of ob
// permuted in place through a one-chunk scratch
GLUE void dra_perm(int32_t *__restrict ob, int32_t *__restrict tmp) {
  uint8_t *o = (uint8_t *)ob, *t = (uint8_t *)tmp;
  for (int c = 0; c < 4; c++) {
    uint8_t *ch = o + 2304 * c;
    for (int i = 0; i < 2304; i += 32)
      aie::store_v(t + i, aie::load_v<32>(ch + i));
    for (int q = 0; q < 4; q++)
      for (int l = 0; l < 2; l++)
        for (int i = 0; i < 288; i += 32)
          aie::store_v(ch + (q * 2 + l) * 288 + i,
                       aie::load_v<32>(t + (l * 4 + q) * 288 + i));
  }
}

// a buffer the cascade filled, written once so the DMA sends a produced
// buffer (AIR does not count a cascade get as a writer)
GLUE void dra_touch(int32_t *__restrict b) { b[1023] = b[1023]; }

} // extern "C"
