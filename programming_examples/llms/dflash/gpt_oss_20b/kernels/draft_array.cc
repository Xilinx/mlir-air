// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The array core of drafter_npu_fused.py (the GPT-OSS drafters as one
// 8-wave dispatch). Per wave, all Q4_1 (q41_b8.cc, included unchanged):
//   QKV        4 passes over x1 (layers24's), the row groups flushed to the
//              column's pre core
//   O partial  over the 8 o chunks of the column's attention pair (held in
//              L1), 24 row groups in 2 passes of 12 (layers24's)
//   FFN        the column's quarter of the 7680 intermediate dims (1920 =
//              15 row groups of gate and of up, interleaved): 4 passes over
//              x2 of 8, 8, 8, 6 row groups; after each pass SiLU(gate) up of
//              its row-group pairs as h pieces (bf16, then two-limb bfp16
//              tiles) gathered down the column on the cascade, row 2 sends
//              the 128-dim h chunk into the column's h path; then down over
//              the 15 h chunks into 23 row-group sums, flushed as 24 (the
//              last zero) to the residual cores.
//
// st, float32 words: [ST_ACC] 12 accumulators of 256 | [ST_H] h bf16 [8][32]
//   | [ST_SUM] the down sums [23 rg][256]; during QKV/O the 8 o chunks
//   (2304 B each) sit at ST_SUM.
// cnt, int32 [64]: XP (next x buffer) and WP (next weight buffer) kept across
//   waves (the core's two S2MM BD rings alternate their two buffers whatever
//   the phase), reset only by the dispatch's first wave; loop bounds as
//   run-time values so the core's loops stay loops.

#include "b8_common.h"
namespace q41ns {
#include "q41_b8.cc"
}

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int CH = 2304;
constexpr int ST_ACC = 0, ST_H = 12 * 256, ST_SUM = ST_H + 128;
constexpr int NRG_DN = 23;
constexpr int HDUM = 7; // h-path dummies before the pair's 8 o chunks
// QKV passes over x1: local row groups [Q_R0[p], Q_R0[p] + Q_NR[p])
constexpr int Q_NR[4] = {3, 3, 2, 2}, Q_R0[4] = {0, 3, 6, 8};
// FFN gate/up passes: row groups (gate, up interleaved) per pass
constexpr int G_NR[4] = {8, 8, 8, 6};

enum {
  XP = 0,
  WP,
  NR,
  R0,
  NH,
  HOI,
  COL,
  ROW,
  K2 = 16,
  K4,
  K7,
  K8,
  K10,
  K12,
  K15,
  K23,
  K24,
};

inline BV neg_identity() {
  alignas(aie::vector_decl_align) int8 t[64];
  for (int i = 0; i < 64; i++)
    t[i] = (i / 8 == i % 8) ? -1 : 0;
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 v = {aie::load_v<64>(t), ex};
  return BV(v);
}

// moe16's h_tiles: h bf16 [8 tokens][32] -> 4 column tiles, two limbs
inline void h_tiles(const bf16 *h, uint8_t *out) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const BV ni = neg_identity();
  OS oh((bfp16ebs8 *)out), ol((bfp16ebs8 *)(out + 4 * 72));
  for (int j = 0; j < 4; j++) {
    aie::vector<bf16, 16> a = aie::concat(aie::load_v<8>(h + 0 * 32 + 8 * j),
                                          aie::load_v<8>(h + 1 * 32 + 8 * j));
    aie::vector<bf16, 16> b = aie::concat(aie::load_v<8>(h + 2 * 32 + 8 * j),
                                          aie::load_v<8>(h + 3 * 32 + 8 * j));
    aie::vector<bf16, 16> c = aie::concat(aie::load_v<8>(h + 4 * 32 + 8 * j),
                                          aie::load_v<8>(h + 5 * 32 + 8 * j));
    aie::vector<bf16, 16> d = aie::concat(aie::load_v<8>(h + 6 * 32 + 8 * j),
                                          aie::load_v<8>(h + 7 * 32 + 8 * j));
    VB v = aie::concat(aie::concat(a, b), aie::concat(c, d));
    ACC acc;
    acc.from_vector(v);
    BV hi = acc.template to_vector<bfp16ebs8>();
    BV lo = mma(acc, hi, ni).template to_vector<bfp16ebs8>();
    oh << hi;
    ol << lo;
  }
}

inline void copy_chunk(uint8_t *d, const uint8_t *s) {
  for (int i = 0; i < CH; i += 64)
    aie::store_v(d + i, aie::load_v<64>(s + i));
}

// token t's 32 rows of a q41 accumulator ([4 row tiles][8 tokens][8 rows])
inline aie::vector<float, 32> acc_row(const float *a, int t) {
  return aie::concat(
      aie::concat(aie::load_v<8>(a + t * 8), aie::load_v<8>(a + (8 + t) * 8)),
      aie::concat(aie::load_v<8>(a + (16 + t) * 8),
                  aie::load_v<8>(a + (24 + t) * 8)));
}

inline aie::vector<bf16, 32> to_bf(aie::vector<float, 32> v) {
  aie::accum<accfloat, 32> a;
  a.from_vector(v);
  return a.template to_vector<bf16>();
}

} // namespace

#define GLUE __attribute__((minsize))

extern "C" {

GLUE void dr_init(int32_t *__restrict cnt, int32_t lay, int32_t c, int32_t r) {
  if (lay == 0) {
    for (int i = 0; i < 64; i++)
      cnt[i] = 0;
  }
  cnt[COL] = c;
  cnt[ROW] = r;
  cnt[HOI] = 0;
  cnt[K2] = 2;
  cnt[K4] = 4;
  cnt[K7] = HDUM;
  cnt[K8] = 8;
  cnt[K10] = 10;
  cnt[K12] = 12;
  cnt[K15] = 15;
  cnt[K23] = 23;
  cnt[K24] = 24;
}

// an x chunk in: copy to xc (the DMA buffer is released at once)
GLUE void dr_x(uint8_t *__restrict x, uint8_t *__restrict xc,
               int32_t *__restrict cnt) {
  copy_chunk(xc, x);
  cnt[XP] ^= 1;
}

// h-path chunk i of the QKV unit: 0-6 dummies, 7-14 the pair's o (into
// ST_SUM)
GLUE void dr_ho(uint8_t *__restrict x, float *__restrict st,
                int32_t *__restrict cnt) {
  const int i = cnt[HOI]++;
  if (i >= HDUM)
    copy_chunk((uint8_t *)(st + ST_SUM) + (i - HDUM) * CH, x);
  cnt[XP] ^= 1;
}

// a dummy h-path chunk: a write, so each send is of a produced buffer
GLUE void dr_dum(uint8_t *__restrict hu) { ((int32_t *)hu)[0] = 0; }

GLUE void dr_qzero(float *__restrict st, int32_t n) {
  for (int i = 0; i < n * 256; i += 32)
    aie::store_v(st + i, aie::zeros<float, 32>());
}

GLUE void dr_szero(float *__restrict st) {
  for (int i = 0; i < NRG_DN * 256; i += 32)
    aie::store_v(st + ST_SUM + i, aie::zeros<float, 32>());
}

GLUE void dr_qpass(int32_t *__restrict cnt, int32_t p) {
  cnt[NR] = Q_NR[p];
  cnt[R0] = Q_R0[p];
}

GLUE void dr_gpass(int32_t *__restrict cnt, int32_t p) {
  cnt[NR] = G_NR[p];
  cnt[NH] = G_NR[p] / 2;
  cnt[R0] = 0;
}

// QKV / gate-up: acc R0 + j += the block against xc
void dr_qblk(uint8_t *__restrict xc, uint8_t *__restrict w,
             float *__restrict st, int32_t *__restrict cnt, int32_t j) {
  q41ns::q41_b8_block(xc, w, st + 256 * (cnt[R0] + j));
  cnt[WP] ^= 1;
}

// O: acc j += the block against o chunk k (in L1)
void dr_oblk(float *__restrict st, uint8_t *__restrict w,
             int32_t *__restrict cnt, int32_t j, int32_t k) {
  q41ns::q41_b8_block((uint8_t *)(st + ST_SUM) + k * CH, w, st + 256 * j);
  cnt[WP] ^= 1;
}

// down: sum j += the block against xc
void dr_dblk(uint8_t *__restrict xc, uint8_t *__restrict w,
             float *__restrict st, int32_t *__restrict cnt, int32_t j) {
  q41ns::q41_b8_block(xc, w, st + ST_SUM + 256 * j);
  cnt[WP] ^= 1;
}

GLUE void dr_qflush(float *__restrict st, float *__restrict yb, int32_t j) {
  q41ns::q41_b8_flush(st + 256 * j, yb);
}

// down sum j out; j = 23 pads to O's 24 row groups (zeros)
GLUE void dr_sflush(float *__restrict st, float *__restrict yb, int32_t j) {
  if (j < NRG_DN)
    q41ns::q41_b8_flush(st + ST_SUM + 256 * j, yb);
  else
    for (int i = 0; i < 256; i += 32)
      aie::store_v(yb + i, aie::zeros<float, 32>());
}

// h = SiLU(gate) up of the pass's row-group pair q (accumulators 2q, 2q+1),
// as the reference rounds it: gate and up to bf16, SiLU to bf16, the
// product to bf16; then its two-limb tiles into hp
void dr_glu(float *__restrict st, uint8_t *__restrict hp, int32_t q) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *g = st + ST_ACC + 2 * q * 256, *u = g + 256;
  bf16 *h = (bf16 *)(st + ST_H);
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
  const auto lo = aie::broadcast<bf16, 32>(-87.0f);
  const auto hi = aie::broadcast<bf16, 32>(55.0f);
  for (int t = 0; t < 8; t++) {
    const aie::vector<bf16, 32> gb = to_bf(acc_row(g, t));
    const aie::vector<bf16, 32> ub = to_bf(acc_row(u, t));
    // e^-g, then 1 / (1 + e^-g) (recip_bf16 holds for d up to 2^80)
    const aie::vector<bf16, 32> ng =
        aie::mul(gb, (bf16)-1.0f).template to_vector<bf16>();
    const aie::vector<bf16, 32> e = exp_bf16(aie::clamp(ng, lo, hi));
    aie::accum<accfloat, 32> d = aie::mul(e, ones);
    d = aie::mac(d, ones, ones);
    const aie::vector<bf16, 32> r = recip_bf16(d.template to_vector<bf16>());
    const aie::vector<bf16, 32> s = aie::mul(gb, r).template to_vector<bf16>();
    aie::store_v(h + 32 * t, aie::mul(s, ub).template to_vector<bf16>());
  }
  h_tiles(h, hp);
}

// moe16_place: this core's piece into the cascade buffer, and a copy of it
// for the h path (row 2)
void dr_place(uint8_t *__restrict hp, int32_t *__restrict hb,
              uint8_t *__restrict hu, int32_t *__restrict cnt) {
  uint8_t *b = (uint8_t *)hb;
  uint8_t *d = b + cnt[ROW] * 576;
  for (int i = 0; i < 576; i += 64)
    aie::store_v(d + i, aie::load_v<64>(hp + i));
  for (int i = 0; i < 4 * 576; i += 64)
    aie::store_v(hu + i, aie::load_v<64>(b + i));
}

} // extern "C"
