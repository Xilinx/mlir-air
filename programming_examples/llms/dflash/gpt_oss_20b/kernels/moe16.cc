// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The 16-core GPT-OSS MoE for 8 token rows, on the verified mx_b8 kernels
// (included, unchanged). A core (column c, row r) takes row block r of every
// row group of its column's experts, one per turn, a 2560-byte MXFP4 block per
// step. A turn is UNIT = 1587 steps, column block outermost so that x and h
// pass by in few transfers:
//   gate/up: 4 passes over row groups 0-11, 12-23, 24-35, 36-45 (pairs of
//            gate 2i, up 2i + 1); per pass, per column block cb, the x chunk
//            (a column block of x, two bfp16 limbs, 2304 bytes), then the
//            pass's row groups, each into its own accumulator. A pass's pairs
//            leave in the first steps of the next pass (or of down): the
//            clamped SwiGLU of the pair (bf16) and the core's 32 columns of
//            it as two-limb bfp16 tiles, one pair every other step, then a
//            token piece;
//   down:    per column block cb the h chunk, then row groups 46..68; each
//            block's rows times the slot's per-token score added into the
//            core's sum, float32; after its last block, a token piece.
// The x stream per turn: 4 x [plan chunk, x chunks 0..22], then h chunks
// 0..22. The cores are state machines on count-free rings; they stop once the
// column's last turn is out, and every dispatch reconfigures the array.
//
// st, float32 words: [ST_ACC] 12 accumulators | [ST_T] down block |
//   [ST_H] h bf16 [8][32] | [ST_SC] the turn's scores as bf16 limbs, hi [8]
//   then lo [8] | [ST_SUM] the sum
//   [23 row groups][8 tokens][32 rows]
// plan, int32 words: [0] turns, [1 + c] turns of column c, [7] 0, [8 + s]
//   expert of slot s (-1 empty), from [64] scores float32 [32 slots][8]

#include "mx_b8.cc"

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int UNIT = 69 * 23, GU = 46 * 23;
constexpr int PASS_ROWS[4] = {12, 12, 12, 10};
constexpr int PASS_STEPS = 12 * 23; // passes 0-2; pass 3 has 10 * 23
constexpr int ST_ACC = 0, ST_T = 12 * 256, ST_H = ST_T + 256,
              ST_SC = ST_H + 128, ST_SUM = ST_SC + 128;
constexpr int NRG_DN = 23;
constexpr int P_IDS = 8, P_SC = 64;

// -I as a weight tile: mma(a, x, NEG_I) = a - x
inline BV neg_identity() {
  alignas(aie::vector_decl_align) int8 t[64];
  for (int i = 0; i < 64; i++)
    t[i] = (i / 8 == i % 8) ? -1 : 0;
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 v = {aie::load_v<64>(t), ex};
  return BV(v);
}

// h bf16 [8 tokens][32 columns] -> 4 column tiles [8 tokens][8] as two bfp16
// limbs: hi tiles (288 bytes), then lo tiles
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

// sum[token][32 rows] += acc (acc layout) x score[token], float32 to about
// 2^-16: acc and the score (sh + sl) each as two bf16 limbs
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

} // namespace

extern "C" {

// cnt, int32: flags [0..3] x gets (first into buffer 0 / 1, second into
// 0 / 1), [4] x buffer of the step, [5] h piece out, [6] sum out (stays
// set: nothing comes after the column's last turn); state [8]
// step, [9] turn, [10] column's turns, [11] next x buffer, [12] a plan chunk
// is next, [13] pairs pending, [14] column, [15] row, [16] debug sent, [17]
// pass (4: down), [18] column block, [19] row group in the pass, [20] the
// pass's row groups, [21] step in the pass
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
  LOCAL
};

// Debug builds (-DDBG=k) send the sum early, at event k, with the state in
// its first 32 words: 1 the first plan chunk, 2 the first step, 3 the first h
// piece, 4 the first down step, 5 the end of turn 0, 6 step DBGU of turn 0,
// 7 before the x chunk of step DBGX, 8 after it
#ifndef DBGT
#define DBGT 0
#endif
static inline void dbg(float *st, int32_t *cnt, int ev) {
#ifdef DBG
  if (ev == DBG && !cnt[DBGS]) {
    int32_t *o = (int32_t *)(st + ST_SUM);
    for (int i = 0; i < 32; i++)
      o[i] = cnt[i];
    o[31] = ev;
    cnt[DONE] = 1;
    cnt[DBGS] = 1;
  }
#endif
}

void moe16_reset(int32_t *__restrict cnt, int32_t c, int32_t r) {
  for (int i = 0; i < 32; i++)
    cnt[i] = 0;
  cnt[COL] = c;
  cnt[ROW] = r;
  cnt[NROWS] = PASS_ROWS[0];
}

// Before a step: which x chunks it takes first (a plan chunk and an x chunk
// at the start of a pass, an x or h chunk at a new column block)
void moe16_pre(int32_t *__restrict cnt, float *__restrict st) {
  for (int i = 0; i < DONE; i++)
    cnt[i] = 0;
  const int s = cnt[STEP];
#ifdef DBGX
  if (s == DBGX && cnt[TURN] == DBGT)
    dbg(st, cnt, 7);
#endif
  // a new column block every pass's-row-groups steps; a plan chunk first at
  // the start of each gate/up pass
  const bool need = cnt[J] == 0;
  const bool plan = need && cnt[CB] == 0 && cnt[PASS] < 4;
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

// An x chunk in: a plan chunk is read at the start of a turn; an x or h
// chunk is copied to xc, where the steps of its column block read it (the
// DMA's buffer is released as soon as its block of code ends)
void moe16_xin(uint8_t *__restrict x, uint8_t *__restrict xc,
               float *__restrict st, int32_t *__restrict cnt) {
#ifdef DBGX
  if (cnt[STEP] == DBGX && cnt[TURN] == DBGT && !cnt[HDR])
    dbg(st, cnt, 8);
#endif
  if (!cnt[HDR]) {
    for (int i = 0; i < 2304; i += 64)
      aie::store_v(xc + i, aie::load_v<64>(x + i));
    return;
  }
  cnt[HDR] = 0;
  if (cnt[STEP] != 0)
    return;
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
  dbg(st, cnt, 1);
}

// The step: x its chunk, w its block; hpiece the pending pair's h tiles
void moe16_step(uint8_t *__restrict x, uint8_t *__restrict w,
                float *__restrict st, uint8_t *__restrict hpiece,
                int32_t *__restrict cnt) {
  const int s = cnt[STEP];
  const int p = cnt[PASS], cb = cnt[CB], j = cnt[J], n = cnt[NROWS];
  const int local = cnt[LOCAL];
  const bool gu = p < 4;
  const bool pass_end = cb == 22 && j == n - 1;
  float *acc = gu ? st + ST_ACC + j * 256 : st + ST_T;
  // the last pass's pairs, before their accumulators are cleared: pair q at
  // local step 2q, then the token piece
  const int np = cnt[PEND];
  if (np && local % 2 == 0) {
    const int q = local / 2;
    if (q < np) {
      bf16 *h = (bf16 *)(st + ST_H);
      mx_b8_glu(st + ST_ACC + 2 * q * 256, st + ST_ACC + (2 * q + 1) * 256, h);
      h_tiles(h, hpiece);
      dbg(st, cnt, 3);
    } else {
      cnt[PEND] = 0;
    }
    cnt[HF] = 1;
  }
  if (gu) {
    if (cb == 0)
      mx_b8_zero(acc);
    mx_b8_block(x, w, acc, cb);
    if (pass_end)
      cnt[PEND] = PASS_ROWS[p] / 2;
  } else {
    dbg(st, cnt, 4);
    mx_b8_zero(acc);
    mx_b8_block(x, w, acc, cb);
    const bf16 *sh = (const bf16 *)(st + ST_SC);
    add_scaled(acc, sh, sh + 8, st + ST_SUM + j * 256);
    // the token piece of down
    if (s == UNIT - 1)
      cnt[HF] = 1;
  }
  dbg(st, cnt, 2);
#ifdef DBG
  // 9: the end of pass 0 of turn 0: its 12 accumulators; 10: h chunk DBGU
  // as down of turn 0 receives it
  if (DBG == 9 && s == PASS_STEPS - 1 && cnt[TURN] == 0 && !cnt[DBGS]) {
    for (int i = 0; i < 12 * 256; i++)
      st[ST_SUM + i] = st[ST_ACC + i];
    cnt[DONE] = 1;
    cnt[DBGS] = 1;
  }
#ifdef DBGU
  if (DBG == 11 && s == DBGU && cnt[TURN] == 0 && !cnt[DBGS]) {
    for (int i = 0; i < 2304; i++)
      ((uint8_t *)(st + ST_SUM))[i] = x[i];
    for (int i = 0; i < 2560; i++)
      ((uint8_t *)(st + ST_SUM))[2304 + i] = w[i];
    for (int i = 0; i < 256; i++)
      st[ST_SUM + 1216 + i] = acc[i];
    cnt[DONE] = 1;
    cnt[DBGS] = 1;
  }
  if (DBG == 10 && s == GU + 23 * DBGU && cnt[TURN] == 0 && !cnt[DBGS]) {
    for (int i = 0; i < 2304; i++)
      ((uint8_t *)(st + ST_SUM))[i] = x[i];
    cnt[DONE] = 1;
    cnt[DBGS] = 1;
  }
#endif
#endif
#ifdef DBGU
  if (s == DBGU && cnt[TURN] == DBGT)
    dbg(st, cnt, 6);
#endif
  // the counters, for the next step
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
      const int np = p + 1 == 5 ? 0 : p + 1;
      cnt[PASS] = np;
      cnt[NROWS] = np < 4 ? PASS_ROWS[np] : NRG_DN;
    }
  }
  if (s + 1 < UNIT) {
    cnt[STEP] = s + 1;
  } else {
    cnt[STEP] = 0;
    cnt[TURN] += 1;
    dbg(st, cnt, 5);
    if (cnt[TURN] == cnt[NTURN])
      cnt[DONE] = 1;
  }
}

// The core's h piece into its slot of the column's [4 cores][576] (hb, for
// the cascade), and all of it as bytes (hu, for the DMA)
void moe16_place(uint8_t *__restrict hp, int32_t *__restrict hb,
                 uint8_t *__restrict hu, int32_t *__restrict cnt) {
  uint8_t *b = (uint8_t *)hb;
  uint8_t *d = b + cnt[ROW] * 576;
  for (int i = 0; i < 576; i += 64)
    aie::store_v(d + i, aie::load_v<64>(hp + i));
  for (int i = 0; i < 4 * 576; i += 64)
    aie::store_v(hu + i, aie::load_v<64>(b + i));
}

// The controller. Per column the transfers go in sequence k = 5 t + kind,
// kinds 0-3 the gate/up passes of turn t (row groups 0, 12, 24: shape A;
// 36: shape B), 4 its down (shape C); two are in flight. Each kind's token
// (its cores are past it: the pass's h pieces are out, or down is done)
// completes a round once every live column's is in; the round's transfer is
// then done, and the next one starts. A transfer starts on the BD of its site:
// A0 (passes 0, 2), A1 (pass 1), B, C, so a BD is free again when restarted.
// cs, int32: flags [4 c + site] start column c's transfer on that site, of
// expert [16 + 4 c + site] from row group [32 + 4 c + site]; [48] start x;
// state [52] plan read, [53] tokens in, [54] tokens expected, [55] round,
// [56 + c] column c's next transfer
void moe16_ctl_reset(int32_t *__restrict cs) {
  for (int i = 0; i < 64; i++)
    cs[i] = 0;
}

static int live(const int32_t *pb, int t) {
  int n = 0;
  for (int c = 0; c < 4; c++)
    n += pb[1 + c] > t;
  return n;
}

static void start(const int32_t *pb, int32_t *cs, int c) {
  const int k = cs[56 + c];
  if (k >= 5 * pb[1 + c])
    return;
  int kind = k % 5;
  const int t = k / 5;
#ifdef DBGSEQ
  // debug: down's transfer second
  static const int ORDER[5] = {0, 4, 1, 2, 3};
  kind = ORDER[kind];
#endif
  static const int SITE[5] = {0, 1, 0, 2, 3};
  static const int ROW0[5] = {0, 12, 24, 36, 46};
  const int site = SITE[kind];
  cs[4 * c + site] = 1;
  cs[16 + 4 * c + site] = pb[P_IDS + 4 * t + c];
  cs[32 + 4 * c + site] = ROW0[kind];
  cs[56 + c] = k + 1;
}

// A message in: the plan's head first, then the columns' tokens
void moe16_ctl(int32_t *__restrict tb, int32_t *__restrict pb,
               int32_t *__restrict cs) {
  for (int i = 0; i < 16; i++)
    cs[i] = 0;
  cs[48] = 0;
  if (!cs[52]) {
    for (int i = 0; i < 64; i++)
      pb[i] = tb[i];
    cs[52] = 1;
    cs[53] = 0;
    cs[54] = live(pb, 0);
    cs[55] = 0;
    // sites 0 then 1: the program's order is the queue's
#ifndef WINDOW
#define WINDOW 2
#endif
    for (int c = 0; c < 4; c++)
      for (int i = 0; i < WINDOW; i++)
        start(pb, cs, c);
    cs[48] = cs[54] > 0;
    return;
  }
  if (++cs[53] < cs[54])
    return;
  const int r = cs[55], t = r / 5, k = r % 5;
  for (int c = 0; c < 4; c++)
    if (pb[1 + c] > t)
      start(pb, cs, c);
  // x of turn t + 1 once its last gate/up pass is past: its buffer is free
  if (k == 3 && live(pb, t + 1) > 0)
    cs[48] = 1;
  cs[55] = r + 1;
  cs[53] = 0;
  cs[54] = live(pb, (r + 1) / 5);
}

} // extern "C"
