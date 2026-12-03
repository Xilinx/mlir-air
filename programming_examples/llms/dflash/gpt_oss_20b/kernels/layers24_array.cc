// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The array core of layers24.py (the fused 24-wave verify body): one program
// for a wave's QKV (Q4_1, 4 passes over x1), its O projection as a column
// partial (Q4_1 over the 8 o chunks of the column's attention pair, held in
// L1) and its MoE turns (MXFP4, moe16's state machine). The verified block
// kernels are included unchanged: q41_b8.cc (in a namespace of its own: its
// helpers' names clash with mx_b8.cc's) and mx_b8.cc.
//
// st, float32 words (moe16's layout): [ST_ACC] 12 accumulators of 256 |
//   [ST_T] down block | [ST_H] h bf16 [8][32] | [ST_SC] the turn's scores as
//   bf16 limbs | [ST_SUM] the MoE sum [23 rg][8 tokens][32 rows]. QKV uses
//   accumulators 0-9, O 0-11 per pass; during QKV/O the 8 o chunks (2304 B
//   each) sit at ST_SUM (zeroed again by the first MoE turn).
//
// cnt, int32 [64]: moe16's enum (0..21) and, kept across waves, XP (next x
//   buffer) and WP (next weight buffer): the core's two S2MM BD rings
//   alternate their two buffers whatever the phase, so the program tracks the
//   parity. They are reset only by the dispatch's first wave.

#include "b8_common.h"
namespace q41ns {
#include "q41_b8.cc"
}
#include "mx_b8.cc"

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int CH = 2304;
constexpr int UNIT = 69 * 23;
constexpr int PASS_ROWS[4] = {12, 12, 12, 10};
constexpr int ST_ACC = 0, ST_T = 12 * 256, ST_H = ST_T + 256,
              ST_SC = ST_H + 128, ST_SUM = ST_SC + 128;
constexpr int NRG_DN = 23;
constexpr int P_IDS = 8, P_SC = 64;
// QKV passes over x1: local row groups [Q_R0[p], Q_R0[p] + Q_NR[p])
constexpr int Q_NR[4] = {3, 3, 2, 2}, Q_R0[4] = {0, 3, 6, 8};
constexpr int32_t TOKEN = 0x70CE0000;

enum {
  XA0,
  XA1,
  XB0,
  XB1,
  CX,
  HF,
  DONE,
  STEP = 8,
  TURN,
  NTURN,
  XP,
  HDR,
  PEND,
  COL,
  ROW,
  DBGS,
  PASS,
  CB,
  J,
  NROWS,
  LOCAL,
  WP = 24, // next weight buffer (kept across waves)
  TALL,    // T: the wave's MoE units
  NR,      // QKV pass: row groups
  R0,      //   and the first
  SKIP,    // the first MoE unit's first plan chunk is already read
  LIVE,    // this unit is a live turn of the column
  UIDX,    // MoE unit index
  HOI,     // the QKV unit's h-feed chunk counter
  // loop bounds, as run-time values so the core's loops stay loops
  K2 = 40,
  K4,
  K8,
  K10,
  K11,
  K12,
  K23,
  K96,
  K119,
  KUNIT,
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

// moe16's add_scaled
inline void add_scaled(const float *acc, const bf16 *sh, const bf16 *sl,
                       float *sum) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  for (int t = 0; t < 8; t++) {
    aie::vector<float, 32> a =
        aie::concat(aie::concat(aie::load_v<8>(acc + t * 8),
                                aie::load_v<8>(acc + (8 + t) * 8)),
                    aie::concat(aie::load_v<8>(acc + (16 + t) * 8),
                                aie::load_v<8>(acc + (24 + t) * 8)));
    aie::accum<accfloat, 32> aa;
    aa.from_vector(a);
    aie::vector<bf16, 32> ah = aa.template to_vector<bf16>();
    aie::vector<bf16, 32> al =
        aie::msc(aa, ah, (bf16)1.0f).template to_vector<bf16>();
    aie::accum<accfloat, 32> o;
    o.from_vector(aie::load_v<32>(sum + t * 32));
    o = aie::mac(o, ah, sh[t]);
    o = aie::mac(o, ah, sl[t]);
    o = aie::mac(o, al, sh[t]);
    o = aie::mac(o, al, sl[t]);
    aie::store_v(sum + t * 32, o.template to_vector<float>());
  }
}

inline void copy_chunk(uint8_t *d, const uint8_t *s) {
  for (int i = 0; i < CH; i += 64)
    aie::store_v(d + i, aie::load_v<64>(s + i));
}

// the turn's scores (slot 4 t + c) as bf16 limbs, from a plan chunk
inline void read_plan(const uint8_t *x, float *st, int32_t *cnt) {
  const int32_t *pl = (const int32_t *)x;
  const float *ps = (const float *)x + P_SC;
  const int c = cnt[COL], t = cnt[TURN];
  cnt[NTURN] = pl[1 + c];
  bf16 *sh = (bf16 *)(st + ST_SC);
  for (int k = 0; k < 8; k++) {
    const float v = ps[(4 * t + c) * 8 + k];
    sh[k] = (bf16)v;
    sh[8 + k] = (bf16)(v - (float)sh[k]);
  }
  if (t == 0)
    for (int i = 0; i < NRG_DN * 256; i += 32)
      aie::store_v(st + ST_SUM + i, aie::zeros<float, 32>());
}

} // namespace

#define GLUE __attribute__((minsize))

extern "C" {

// ---------------------------------------------------------------- general

GLUE void ar_init(int32_t *__restrict cnt, int32_t lay, int32_t c, int32_t r) {
  if (lay == 0) {
    for (int i = 0; i < 64; i++)
      cnt[i] = 0;
  }
  cnt[COL] = c;
  cnt[ROW] = r;
  cnt[HOI] = 0;
  cnt[K2] = 2;
  cnt[K4] = 4;
  cnt[K8] = 8;
  cnt[K10] = 10;
  cnt[K11] = 11;
  cnt[K12] = 12;
  cnt[K23] = 23;
  cnt[K96] = 96;
  cnt[K119] = 119;
  cnt[KUNIT] = UNIT;
  cnt[K24] = 24;
}

// an x chunk in: copy to xc (the DMA buffer is released at once)
GLUE void ar_x(uint8_t *__restrict x, uint8_t *__restrict xc,
               int32_t *__restrict cnt) {
  copy_chunk(xc, x);
  cnt[XP] ^= 1;
}

// an x chunk not used
GLUE void ar_xd(uint8_t *__restrict x, int32_t *__restrict cnt) {
  cnt[XP] ^= 1;
}

// h feed chunk i of the QKV unit: 0-11 dummies, 12-19 the pair's o (into
// ST_SUM), 20-22 padding
GLUE void ar_ho(uint8_t *__restrict x, float *__restrict st,
                int32_t *__restrict cnt) {
  const int i = cnt[HOI]++;
  if (i >= 12 && i < 20)
    copy_chunk((uint8_t *)(st + ST_SUM) + (i - 12) * CH, x);
  cnt[XP] ^= 1;
}

// the column's row-2 core: its token piece (column, unit) at the end of a
// unit; the controller reads words 0-1
GLUE void ar_tok(uint8_t *__restrict hu, int32_t *__restrict cnt) {
  int32_t *w = (int32_t *)hu;
  w[0] = TOKEN | cnt[COL];
  w[1] = cnt[UIDX];
  w[6] = 0;
}

// a dummy h-path chunk: a write, so each send is of a produced buffer
GLUE void ar_dum(uint8_t *__restrict hu) { ((int32_t *)hu)[0] = 0; }

// ---------------------------------------------------------------- Q4_1

GLUE void ar_qzero(float *__restrict st, int32_t n) {
  for (int i = 0; i < n * 256; i += 32)
    aie::store_v(st + i, aie::zeros<float, 32>());
}

GLUE void ar_qpass(int32_t *__restrict cnt, int32_t p) {
  cnt[NR] = Q_NR[p];
  cnt[R0] = Q_R0[p];
}

// QKV: acc R0 + j += the block against xc
void ar_qblk(uint8_t *__restrict xc, uint8_t *__restrict w,
             float *__restrict st, int32_t *__restrict cnt, int32_t j) {
  q41ns::q41_b8_block(xc, w, st + 256 * (cnt[R0] + j));
  cnt[WP] ^= 1;
}

// O: acc j += the block against o chunk k (in L1)
void ar_oblk(float *__restrict st, uint8_t *__restrict w,
             int32_t *__restrict cnt, int32_t j, int32_t k) {
  q41ns::q41_b8_block((uint8_t *)(st + ST_SUM) + k * CH, w, st + 256 * j);
  cnt[WP] ^= 1;
}

GLUE void ar_qflush(float *__restrict st, float *__restrict yb, int32_t j) {
  q41ns::q41_b8_flush(st + 256 * j, yb);
}

// ---------------------------------------------------------------- MoE

// the first MoE unit's first plan chunk: T, this column's turns, turn 0's
// scores; the step machine then skips that chunk
GLUE void mo_plan0(uint8_t *__restrict x, float *__restrict st,
                   int32_t *__restrict cnt) {
  const int32_t *pl = (const int32_t *)x;
  cnt[TALL] = pl[0];
  cnt[TURN] = 0;
  cnt[UIDX] = 0;
  read_plan(x, st, cnt);
  cnt[SKIP] = 1;
  cnt[XP] ^= 1;
}

// before a unit: is it a live turn of the column; the step machine's state
GLUE void mo_unit(int32_t *__restrict cnt) {
  cnt[LIVE] = cnt[TURN] < cnt[NTURN];
  cnt[STEP] = 0;
  cnt[PASS] = 0;
  cnt[CB] = 0;
  cnt[J] = 0;
  cnt[NROWS] = PASS_ROWS[0];
  cnt[LOCAL] = 0;
  cnt[PEND] = 0;
  cnt[HDR] = 0;
}

// after a unit
GLUE void mo_next(int32_t *__restrict cnt) {
  cnt[TURN] += 1;
  cnt[UIDX] += 1;
}

// moe16_pre: which x chunks the step takes first (XP is the next buffer)
GLUE void mo_pre(int32_t *__restrict cnt) {
  for (int i = 0; i < DONE; i++)
    cnt[i] = 0;
  const bool need = cnt[J] == 0;
  bool plan = need && cnt[CB] == 0 && cnt[PASS] < 4;
  if (plan && cnt[SKIP]) {
    plan = false;
    cnt[SKIP] = 0;
  }
  if (!need) {
    cnt[CX] = cnt[XP] ^ 1;
    return;
  }
  const int xp = cnt[XP];
  if (plan) {
    cnt[xp ? XA1 : XA0] = 1;
    cnt[xp ? XB0 : XB1] = 1;
    cnt[HDR] = 1;
    cnt[CX] = xp ^ 1;
  } else {
    cnt[xp ? XA1 : XA0] = 1;
    cnt[CX] = xp;
    cnt[XP] = xp ^ 1;
  }
}

// moe16_xin
void mo_xin(uint8_t *__restrict x, uint8_t *__restrict xc, float *__restrict st,
            int32_t *__restrict cnt) {
  if (!cnt[HDR]) {
    copy_chunk(xc, x);
    return;
  }
  cnt[HDR] = 0;
  if (cnt[STEP] != 0)
    return;
  read_plan(x, st, cnt);
}

// moe16_step, one token per unit (sent by the program after the turn), the
// weight parity flipped
void mo_step(uint8_t *__restrict x, uint8_t *__restrict w, float *__restrict st,
             uint8_t *__restrict hpiece, int32_t *__restrict cnt) {
  const int s = cnt[STEP];
  const int p = cnt[PASS], cb = cnt[CB], j = cnt[J], n = cnt[NROWS];
  const int local = cnt[LOCAL];
  const bool gu = p < 4;
  const bool pass_end = cb == 22 && j == n - 1;
  float *acc = gu ? st + ST_ACC + j * 256 : st + ST_T;
  const int np = cnt[PEND];
  if (np && local % 2 == 0) {
    const int q = local / 2;
    if (q < np) {
      bf16 *h = (bf16 *)(st + ST_H);
      mx_b8_glu(st + ST_ACC + 2 * q * 256, st + ST_ACC + (2 * q + 1) * 256, h);
      h_tiles(h, hpiece);
      cnt[HF] = 1;
      if (q == np - 1)
        cnt[PEND] = 0;
    }
  }
  if (gu) {
    if (cb == 0)
      mx_b8_zero(acc);
    mx_b8_block(x, w, acc, cb);
    if (pass_end)
      cnt[PEND] = PASS_ROWS[p] / 2;
  } else {
    mx_b8_zero(acc);
    mx_b8_block(x, w, acc, cb);
    const bf16 *sh = (const bf16 *)(st + ST_SC);
    add_scaled(acc, sh, sh + 8, st + ST_SUM + j * 256);
  }
  cnt[LOCAL] = local + 1;
  if (j + 1 < n) {
    cnt[J] = j + 1;
  } else {
    cnt[J] = 0;
    if (cb + 1 < 23) {
      cnt[CB] = cb + 1;
    } else {
      cnt[CB] = 0;
      cnt[LOCAL] = 0;
      const int nxt = p + 1 == 5 ? 0 : p + 1;
      cnt[PASS] = nxt;
      cnt[NROWS] = nxt < 4 ? PASS_ROWS[nxt] : NRG_DN;
    }
  }
  cnt[STEP] = s + 1;
  cnt[WP] ^= 1;
}

// moe16_place
void mo_place(uint8_t *__restrict hp, int32_t *__restrict hb,
              uint8_t *__restrict hu, int32_t *__restrict cnt) {
  uint8_t *b = (uint8_t *)hb;
  uint8_t *d = b + cnt[ROW] * 576;
  for (int i = 0; i < 576; i += 64)
    aie::store_v(d + i, aie::load_v<64>(hp + i));
  for (int i = 0; i < 4 * 576; i += 64)
    aie::store_v(hu + i, aie::load_v<64>(b + i));
}

// MoE sum row group j out; j = 23 pads to O's 24 row groups (zeros)
GLUE void mo_sflush(float *__restrict st, float *__restrict yb, int32_t j) {
  for (int i = 0; i < 256; i += 32)
    aie::store_v(yb + i, j < NRG_DN ? aie::load_v<32>(st + ST_SUM + 256 * j + i)
                                    : aie::zeros<float, 32>());
}

} // extern "C"
