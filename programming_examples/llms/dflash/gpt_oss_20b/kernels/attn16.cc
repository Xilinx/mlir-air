// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The attention core of kernel_tests/attn16.py: one KV head, over the
// verified attn_b8 kernels (included, unchanged). Its pre core (attn16pre.cc)
// has done the q tiles (att_q) and the head's 8 new K/V rows.
//
//   att16_setup  the run-time scalars into st
//   att16_init   att_init with the sinks after the new rows
//   att16_tail   a block holding some of keys P .. P + 7: the new rows into
//                it, and a copy of it for the cache
//   att16_blk    att_blk on the next block
//   att16_fin    att_fin
//
// kn, bf16: new K rows [8][64] (after bias and RoPE), V rows [8][64] (after
//   bias), then the head's sinks [8] and 8 zeros.
// Blocks: K [8 dim tiles][16 keys][8], then V [2 key halves][8 dim tiles][8
//   keys][8].

// one copy each, inlined into its one caller: the core's program memory has
// no room for more
#define att_q static att_q_unused
#define att_init static att_init_impl
#define att_blk static att_blk_impl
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

GLUE void att16_setup(int32_t *__restrict st, int32_t pos, int32_t win,
                      int32_t b0) {
  st[S_P] = pos;
  st[S_WIN] = win;
  st[S_BLK] = b0;
}

// S_TAIL: the next block is one of the two holding keys P .. P + 7 and goes
// back to the cache
GLUE void att16_mark(int32_t *__restrict st) {
  st[S_TAIL] = st[S_BLK] >= st[S_P] / 16;
}

GLUE void att16_init(bf16 *__restrict kn, bf16 *__restrict m,
                     float *__restrict y) {
  att_init_impl(kn + 1024, m, y);
}

GLUE void att16_tail(bf16 *__restrict kvb, int32_t *__restrict st,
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

void att16_blk(uint8_t *__restrict qb, bf16 *__restrict kvb,
               uint8_t *__restrict kf, uint8_t *__restrict vf,
               bf16 *__restrict m, bf16 *__restrict s, float *__restrict y,
               int32_t *__restrict st) {
  const int b = st[S_BLK]++;
  att_blk_impl(qb, kvb, kf, vf, m, s, y, b, st[S_P], st[S_WIN]);
}

// debug builds (ATT16_DBG bit 1): the block's counter step without att_blk
GLUE void att16_skip(int32_t *__restrict st) { st[S_BLK]++; }

void att16_fin(float *__restrict y, bf16 *__restrict m, bf16 *__restrict kn,
               int32_t *__restrict ot) {
  att_fin_impl(y, m, kn + 1024, (uint8_t *)ot);
}

} // extern "C"
