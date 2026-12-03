// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The planner and the controller of layers24.py.
//
// Planner: the residual cores' joined pieces in (float32 [16 dim tiles][8
// rows][8], 128 columns), out the array's x chunks: two bfp16 limbs, x ~ hi +
// lo with lo the bfp16 of x - hi (model_b8.to_tiles2's layout, the cores'
// rounding). The logits piece ([16][2][32]: row kt (A) at kt 64, row 4 + kt
// (B) at kt 64 + 32) becomes the plan, in moe16's layout: [0] turns T, [1 + c]
// turns of column c, [5] experts in the union, [6] MAGIC, [7] 0, [8 + s]
// expert of slot s (+ 32 lay, -1 empty), from float [64] the scores [32 slots]
// [8 rows]. Selection and softmax are plan_b8's pl_plan (int keys, the
// fixed-point 2^x table), included unchanged.
//
// Controller: the expert weights, re-laid out in stream order (one turn of an
// expert = one transfer per shim channel), two turns in flight per column.

#include "plan_b8.cc"

namespace {

using OS2 = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int32_t MAGIC = 0x504C414E, QKV_KIND = 0x51, TOKEN = 0x70CE0000;
constexpr int PL_IDS = 8, PL_SC = 64;

inline BV neg_identity2() {
  alignas(aie::vector_decl_align) int8 t[64];
  for (int i = 0; i < 64; i++)
    t[i] = (i / 8 == i % 8) ? -1 : 0;
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 v = {aie::load_v<64>(t), ex};
  return BV(v);
}

} // namespace

#define GLUE __attribute__((minsize))

extern "C" {

// ---------------------------------------------------------------- planner

// a joined piece -> one x chunk: hi tiles [16][8][9], then lo tiles
void pl24_tiles(float *__restrict pc, uint8_t *__restrict ch) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const BV ni = neg_identity2();
  OS2 oh((bfp16ebs8 *)ch), ol((bfp16ebs8 *)(ch + 16 * 72));
  for (int kt = 0; kt < 16; kt++) {
    ACC acc;
    acc.from_vector(aie::load_v<64>(pc + kt * 64));
    BV hi = acc.template to_vector<bfp16ebs8>();
    BV lo = mma(acc, hi, ni).template to_vector<bfp16ebs8>();
    oh << hi;
    ol << lo;
  }
}

// the QKV unit's header chunk
GLUE void pl24_hqkv(uint8_t *__restrict ch) {
  int32_t *w = (int32_t *)ch;
  for (int i = 0; i < 2304 / 4; i++)
    w[i] = 0;
  w[1] = QKV_KIND;
  w[6] = MAGIC;
}

// the plan's first 1 KB as the residual cores' message (a whole buffer:
// a put of a slice lost its lock release)
GLUE void pl24_msg(uint8_t *__restrict plan, uint8_t *__restrict msg) {
  for (int i = 0; i < 1024; i += 64)
    aie::store_v(msg + i, aie::load_v<64>(plan + i));
}

// a copy of the plan as a header chunk
GLUE void pl24_hcopy(uint8_t *__restrict plan, uint8_t *__restrict ch) {
  for (int i = 0; i < 2304; i += 64)
    aie::store_v(ch + i, aie::load_v<64>(plan + i));
}

#ifndef FAKET
#define FAKET 1
#endif
// debug/timing: a fixed plan (T = FAKET turns, every slot live, no scores)
GLUE void pl24_fake(float *__restrict pc, uint8_t *__restrict plan,
                    int32_t *__restrict cnt, int32_t lay) {
  int32_t *pi = (int32_t *)plan;
  for (int i = 0; i < 576; i++)
    pi[i] = 0;
  pi[0] = FAKET;
  for (int c = 0; c < 4; c++)
    pi[1 + c] = FAKET;
  pi[5] = 4 * FAKET;
  pi[6] = MAGIC;
  for (int s = 0; s < 32; s++)
    pi[PL_IDS + s] = s < 4 * FAKET ? 32 * lay + s : -1;
  cnt[0] = FAKET;
}

// the plan from the logits piece; cnt[0] = T
void pl24_plan(float *__restrict pc, uint8_t *__restrict plan,
               int32_t *__restrict cnt, int32_t lay) {
  // the logits as pl_plan reads them: lg[(e >> 3) 64 + r 8 + (e & 7)]
  alignas(aie::vector_decl_align) float lg[256];
#pragma clang loop unroll(disable)
  for (int r = 0; r < 8; r++)
#pragma clang loop unroll(disable)
    for (int e = 0; e < 32; e++)
      lg[(e >> 3) * 64 + r * 8 + (e & 7)] =
          pc[(r & 3) * 64 + (r >> 2) * 32 + e];
  // pl_plan's layout into a scratch area at the end of the chunk, then
  // moe16's
  uint8_t *tmp = plan + 1024;
  pl_plan(lg, tmp, 32 * lay, 8);
  const int32_t *ti = (const int32_t *)tmp;
  const float *tf = (const float *)tmp;
  int32_t *pi = (int32_t *)plan;
  float *pf = (float *)plan;
  const int T = ti[0], u = ti[1];
  int32_t ids[32];
  float sc[32 * 8];
#pragma clang loop unroll(disable)
  for (int s = 0; s < 32; s++)
    ids[s] = ti[IDS + s];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 32 * 8; i++)
    sc[i] = tf[SCORES + i];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 64; i++)
    pi[i] = 0;
  pi[0] = T;
#pragma clang loop unroll(disable)
  for (int c = 0; c < 4; c++)
    pi[1 + c] = u > c ? (u - c + 3) / 4 : 0;
  pi[5] = u;
  pi[6] = MAGIC;
  pi[7] = 0;
#pragma clang loop unroll(disable)
  for (int s = 0; s < 32; s++)
    pi[PL_IDS + s] = ids[s];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 32 * 8; i++)
    pf[PL_SC + i] = sc[i];
  cnt[0] = T;
}

// ---------------------------------------------------------------- controller

// cs, int32 [64]: [0..7] start flags [2 c + site], [8..15] their experts,
// [16] messages left, [20 + c] column c's turns, [24 + c] next turn to start,
// [28] T, [29] plan read, [30] the wave, [32..63] the plan's slot experts
GLUE void ct24_init(int32_t *__restrict cs, int32_t lay) {
  for (int i = 0; i < 64; i++)
    cs[i] = 0;
  cs[30] = lay;
}

GLUE void ct24_clear(int32_t *__restrict cs) {
  for (int i = 0; i < 16; i++)
    cs[i] = 0;
}

inline void start(int32_t *cs, int c) {
  const int t = cs[24 + c];
  if (t >= cs[20 + c])
    return;
  const int site = t & 1;
  cs[2 * c + site] = 1;
  cs[8 + 2 * c + site] = cs[32 + 4 * t + c];
  cs[24 + c] = t + 1;
}

// a message: the wave's first MoE head (the plan) starts every column's turns
// 0 and 1; a column's token for unit u starts its turn u + 2. Heads after the
// first and the QKV unit's messages start nothing. Returns via cs.
void ct24_msg(int32_t *__restrict tb, int32_t *__restrict cs) {
  for (int i = 0; i < 16; i++)
    cs[i] = 0;
  if (tb[6] == MAGIC) {
    if (tb[1] == QKV_KIND)
      return;
    if (cs[29]) {
      cs[16] -= 1;
      return;
    }
    cs[29] = 1;
    const int T = tb[0];
    cs[28] = T;
    for (int c = 0; c < 4; c++) {
      cs[20 + c] = tb[1 + c];
      cs[24 + c] = 0;
    }
    for (int s = 0; s < 32; s++)
      cs[32 + s] = tb[PL_IDS + s];
    // the MoE units' messages after this one: 4 T heads and 4 T tokens
    cs[16] = 8 * T - 1;
    cs[17] = 8 * T;
    for (int c = 0; c < 4; c++) {
      start(cs, c);
      start(cs, c);
    }
    return;
  }
  cs[16] -= 1;
  if ((tb[0] & 0xFFFF0000) != TOKEN || !cs[29])
    return;
  start(cs, tb[0] & 3);
}

// after the wave's last message
GLUE void ct24_end(int32_t *__restrict cs) { cs[29] = 0; }

} // extern "C"
