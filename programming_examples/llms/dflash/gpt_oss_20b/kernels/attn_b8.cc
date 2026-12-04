// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// GPT-OSS attention for 8 token rows at positions P .. P + 7 on one core:
// one KV head and its 8 query heads, with the heads' sinks and, on sliding
// layers, a 128-key window. The core takes its q rows, then the cache in
// 16-key blocks, and leaves its heads' outputs as o_proj input tiles.
//
// q rows: bf16 [8 tokens][8 heads][64], without bias.
// RW: cos [8 tokens][32] | sin [8][32] | q bias [8 heads][64], bf16; cos and
//   sin are YaRN's, scale included.
// Every bfp16 operand is two limbs, x ~ hi + lo (lo the bfp16 of x - hi):
// GPT-OSS's outlier dimensions lose too much in one.
// q tiles: bfp16 [token][8 dim tiles][2 limbs] of [8 heads][8 dims], scaled
//   by 1/8.
// KV block: K bf16 [8 dim tiles][16 keys][8], keys after bias and RoPE,
//   then V bf16 [2 key halves][8 dim tiles][8 keys][8].
// m: bf16 [token][16], lanes 0-7 each head's running max, from its sink.
// y: f32 per token [9][8 heads][8], dim tiles, then the denominators.
// kf, vf (att_blk's scratch): a block's K and V as bfp16 tiles [8 dim
//   tiles][2 key halves][2 limbs], K tiles [8 keys][8 dims], V tiles [8
//   dims][8 keys]: in the order the token loop reads them, so that each is
//   one stream (a stream holds one of the core's two lf registers; more
//   streams at once spill them on every read).

#include "b8_common.h"

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int TOK = 8, DH = 64, QH = 8, DT = DH / 8;
constexpr int COS = 0, SIN = TOK * 32, BQ = 2 * TOK * 32;
constexpr int YT = (DT + 1) * 64; // a token's y
constexpr int BLK = 72;           // bytes of a bfp16 8 x 8 tile
constexpr int QT = 2 * DT * BLK;  // a token's q tiles, both limbs
constexpr float STALE = 8.0f;

// lane r * 8 + c is v[r]
inline VB rows8(aie::vector<bf16, 8> v) {
  aie::vector<bf16, 16> b = aie::concat(v, v);
  aie::vector<bf16, 32> c = aie::concat(b, b);
  return aie::transpose(aie::concat(c, c), 8, 8);
}

// -I as a weight tile: mma(a, x, NEG_I) = a - x
inline BV neg_identity() {
  // lanes 9 i (the diagonal) -1, the rest 0
  const auto diag = aie::mask<64>::from_uint64(0x8040201008040201ULL);
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 v = {aie::select((int8)0, (int8)-1, diag), ex};
  return BV(v);
}

// an accumulator as two bfp16 limbs
inline void split(ACC a, BV ni, BV &hi, BV &lo) {
  hi = a.template to_vector<bfp16ebs8>();
  lo = mma(a, hi, ni).template to_vector<bfp16ebs8>();
}

// 64 bf16 as a tile's two limbs into two streams (or one, hi then lo)
inline void put_tile2(OS &oh, OS &ol, BV ni, VB v) {
  ACC a;
  a.from_vector(v);
  BV h, l;
  split(a, ni, h, l);
  oh << h;
  ol << l;
}

// the keys of key half `half` (0..15 as 8 half + k) in lo..hi, as a 32-lane
// mask over [4 heads][8 keys]
inline uint32_t half_bits(int lo, int hi, int half) {
  const int a = lo - 8 * half > 0 ? lo - 8 * half : 0;
  const int b = hi - 8 * half < 7 ? hi - 8 * half : 7;
  if (a > b)
    return 0;
  return ((2u << b) - (1u << a)) * 0x01010101u;
}

// one token's online-softmax step over its scores, the accumulators l and r
// ([8 heads][8 keys] of key halves 0-7 and 8-15): the maxima in m, P's key
// halves as two-limb tiles in p, and in corr (lanes 0-7) old m - new m, the
// log of y's correction; returns whether any head's max moved (all in vector
// ops: no scalar float). ml, mr: live-key masks of the halves, only if
// MASKED.
struct PTiles {
  BV h0, l0, h1, l1;
};

template <bool MASKED>
inline bool softmax_step(ACC l, ACC r, bf16 *m, BV ni, uint32_t ml, uint32_t mr,
                         PTiles &p, aie::vector<bf16, 16> &corr) {
  const auto lo32 = aie::broadcast<bf16, 32>(-87.0f);
  const auto hi32 = aie::broadcast<bf16, 32>(88.0f);
  VB lb = l.template to_vector<bf16>(), rb = r.template to_vector<bf16>();
  if constexpr (MASKED) {
    const auto lowest = aie::broadcast<bf16, 32>(-0x1.FEp127f);
    const auto mL = aie::mask<32>::from_uint32(ml),
               mR = aie::mask<32>::from_uint32(mr);
    lb = aie::concat(aie::select(lowest, lb.template extract<32>(0), mL),
                     aie::select(lowest, lb.template extract<32>(1), mL));
    rb = aie::concat(aie::select(lowest, rb.template extract<32>(0), mR),
                     aie::select(lowest, rb.template extract<32>(1), mR));
  }
  // per-head max: [head][key] -> [key][head], then over the keys
  VB mx = aie::transpose(
      aie::concat(
          aie::max(lb.template extract<32>(0), rb.template extract<32>(0)),
          aie::max(lb.template extract<32>(1), rb.template extract<32>(1))),
      8, 8);
  aie::vector<bf16, 32> a =
      aie::max(mx.template extract<32>(0), mx.template extract<32>(1));
  aie::vector<bf16, 16> b =
      aie::max(a.template extract<16>(0), a.template extract<16>(1));
  aie::vector<bf16, 8> rowmax =
      aie::max(b.template extract<8>(0), b.template extract<8>(1));
  aie::vector<bf16, 8> old_m = aie::load_v<8>(m);
  // a head's max moves only once a block passes it by STALE: P stays below
  // e^STALE, and most blocks then need no rescale
  aie::vector<bf16, 16> grow16 =
      aie::sub(rowmax.template grow<16>(), old_m.template grow<16>());
  aie::vector<bf16, 8> vmax =
      aie::select(old_m.template grow<16>(), rowmax.template grow<16>(),
                  aie::gt(grow16, aie::broadcast<bf16, 16>(STALE)))
          .template extract<8>(0);
  aie::store_v(m, vmax);
  const bool moved =
      (aie::gt(grow16, aie::broadcast<bf16, 16>(STALE)).to_uint32() & 0xFF) !=
      0;
  corr = aie::sub(old_m, vmax).template grow<16>();
  // lane h * 8 + k: head h's max
  const VB vm = rows8(vmax);
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
  auto half_p = [&](ACC acc, uint32_t mk) {
    aie::vector<bf16, 32> e[2];
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
      aie::accum<accfloat, 32> da = acc.template extract<32>(i);
      da = aie::msc(da, vm.template extract<32>(i), ones);
      e[i] = exp_bf16(aie::clamp(da.template to_vector<bf16>(), lo32, hi32));
      if constexpr (MASKED)
        e[i] = aie::select((bf16)0, e[i], aie::mask<32>::from_uint32(mk));
    }
    ACC pa;
    pa.from_vector(aie::concat(e[0], e[1]));
    return pa;
  };
  split(half_p(l, ml), ni, p.h0, p.l0);
  split(half_p(r, mr), ni, p.h1, p.l1);
  return moved;
}

// keys 8 h .. 8 h + 7 of a V block up to key hi (lane 8 k + d is key 8 h + k)
inline aie::mask<64> keys_upto(int hi, int h) {
  const int n = hi - 8 * h + 1; // keys kept
  if (n >= 8)
    return aie::mask<64>::from_uint64(~0ULL);
  return aie::mask<64>::from_uint64(n <= 0 ? 0ULL : (1ULL << (8 * n)) - 1);
}

// a V block as two-limb tiles [dim tile][half][limb] of [8 dims][8 keys],
// keys past hi zeroed
inline void v_tiles(const bf16 *vb, uint8_t *vf, int hi, BV ni) {
  const auto keep0 = keys_upto(hi, 0), keep1 = keys_upto(hi, 1);
  OS os((bfp16ebs8 *)vf);
  for (int d = 0; d < DT; d++) {
    VB v0 = aie::select(aie::zeros<bf16, 64>(), aie::load_v<64>(vb + d * 64),
                        keep0);
    VB v1 = aie::select(aie::zeros<bf16, 64>(),
                        aie::load_v<64>(vb + (DT + d) * 64), keep1);
    put_tile2(os, os, ni, aie::transpose(v0, 8, 8));
    put_tile2(os, os, ni, aie::transpose(v1, 8, 8));
  }
}

} // namespace

extern "C" {

// q tiles from the core's q rows: bias, RoPE at P + t, then 1/8 (exact)
void att_q(bf16 *__restrict qr, bf16 *__restrict rw, uint8_t *__restrict qb) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(aie::vector_decl_align) bf16 q[QH * DH];
  const BV ni = neg_identity();
  for (int t = 0; t < TOK; t++) {
    OS os((bfp16ebs8 *)(qb + t * QT));
    const auto cs = aie::load_v<32>(rw + COS + 32 * t);
    const auto sn = aie::load_v<32>(rw + SIN + 32 * t);
    for (int h = 0; h < QH; h++) {
      const bf16 *x = qr + (t * QH + h) * DH;
      const bf16 *b = rw + BQ + h * DH;
      aie::accum<accfloat, 32> a0 = aie::mul(aie::load_v<32>(x), (bf16)1.0f);
      a0 = aie::mac(a0, aie::load_v<32>(b), (bf16)1.0f);
      aie::accum<accfloat, 32> b0 =
          aie::mul(aie::load_v<32>(x + 32), (bf16)1.0f);
      b0 = aie::mac(b0, aie::load_v<32>(b + 32), (bf16)1.0f);
      aie::vector<bf16, 32> a = a0.template to_vector<bf16>();
      aie::vector<bf16, 32> c = b0.template to_vector<bf16>();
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
    // [dim tile] of [8 heads][8 dims]
    for (int d = 0; d < DT; d++) {
      alignas(aie::vector_decl_align) bf16 tile[64];
      for (int h = 0; h < QH; h++)
        aie::store_v(tile + h * 8, aie::load_v<8>(q + h * DH + d * 8));
      put_tile2(os, os, ni, aie::load_v<64>(tile));
    }
  }
}

// m from the sinks, y zero
void att_init(bf16 *__restrict sinks, bf16 *__restrict m, float *__restrict y) {
  for (int t = 0; t < TOK; t++)
    aie::store_v(m + 16 * t,
                 aie::concat(aie::load_v<8>(sinks), aie::load_v<8>(sinks)));
  for (int i = 0; i < TOK * YT; i += 32)
    aie::store_v(y + i, aie::zeros<float, 32>());
}

} // extern "C"

namespace {

// the token step of att_blk: scores, softmax, P V into the token's y.
// MASKED: the token sees only part of the block (live-key masks ml, mr).
template <bool MASKED>
inline void token_step(const uint8_t *qt, const uint8_t *kf, const uint8_t *vf,
                       bf16 *m, float *yt, BV ni, BV ones, uint32_t ml,
                       uint32_t mr) {
  // scores [8 heads][8 keys] per key half, two chains each (even and odd dim
  // tiles); all four limb products (q lo k lo matters: scores are large)
  BS qs((const bfp16ebs8 *)qt), ks((const bfp16ebs8 *)kf);
  ACC l0 = aie::zeros<accfloat, 64>(), l1 = l0, r0 = l0, r1 = l0;
  for (int d = 0; d < DT; d += 2) {
    BV A, Al, Bl, Br, Bll, Brl;
    qs >> A >> Al;
    ks >> Bl >> Bll >> Br >> Brl;
    l0 = mma(mma(mma(mma(l0, A, Bl), A, Bll), Al, Bl), Al, Bll);
    r0 = mma(mma(mma(mma(r0, A, Br), A, Brl), Al, Br), Al, Brl);
    qs >> A >> Al;
    ks >> Bl >> Bll >> Br >> Brl;
    l1 = mma(mma(mma(mma(l1, A, Bl), A, Bll), Al, Bl), Al, Bll);
    r1 = mma(mma(mma(mma(r1, A, Br), A, Brl), Al, Br), Al, Brl);
  }
  PTiles p;
  aie::vector<bf16, 16> corr;
  const bool moved = softmax_step<MASKED>(aie::add(l0, l1), aie::add(r0, r1), m,
                                          ni, ml, mr, p, corr);
  if (moved) {
    // y *= e^corr, y in two bf16 limbs (the correction is a bf16)
    const auto lo16 = aie::broadcast<bf16, 16>(-87.0f);
    const aie::vector<bf16, 32> cexp = exp_bf16(aie::concat(
        aie::clamp(corr, lo16, aie::broadcast<bf16, 16>(88.0f)), lo16));
    const VB c = rows8(cexp.template extract<8>(0));
    for (int d = 0; d <= DT; d++) {
      ACC a;
      a.from_vector(aie::load_v<64>(yt + d * 64));
      VB hv, lv;
      limbs(a, hv, lv);
      ACC n = aie::mul(hv, c);
      n = aie::mac(n, lv, c);
      aie::store_v(yt + d * 64, n.template to_vector<float>());
    }
  }
  // P V without P lo V lo (no measurable effect on the output)
  BS vs((const bfp16ebs8 *)vf);
  for (int d = 0; d < DT; d += 2) {
    BV Bl, Br, Bll, Brl;
    ACC a, b;
    a.from_vector(aie::load_v<64>(yt + d * 64));
    b.from_vector(aie::load_v<64>(yt + d * 64 + 64));
    vs >> Bl >> Bll >> Br >> Brl;
    a = mma(mma(mma(a, p.h0, Bl), p.h0, Bll), p.l0, Bl);
    a = mma(mma(mma(a, p.h1, Br), p.h1, Brl), p.l1, Br);
    vs >> Bl >> Bll >> Br >> Brl;
    b = mma(mma(mma(b, p.h0, Bl), p.h0, Bll), p.l0, Bl);
    b = mma(mma(mma(b, p.h1, Br), p.h1, Brl), p.l1, Br);
    aie::store_v(yt + d * 64, a.template to_vector<float>());
    aie::store_v(yt + d * 64 + 64, b.template to_vector<float>());
  }
  ACC a;
  a.from_vector(aie::load_v<64>(yt + DT * 64));
  a = mma(mma(a, p.h0, ones), p.l0, ones);
  a = mma(mma(a, p.h1, ones), p.l1, ones);
  aie::store_v(yt + DT * 64, a.template to_vector<float>());
}

} // namespace

extern "C" {

// key block `block` (keys 16 block ..) against the 8 tokens at pos + t;
// win > 0 keeps the last win keys of each token. kf, vf: 2304 B each. s:
// unused.
void att_blk(uint8_t *__restrict qb, bf16 *__restrict kvb,
             uint8_t *__restrict kf, uint8_t *__restrict vf, bf16 *__restrict m,
             bf16 *__restrict s, float *__restrict y, int32_t block,
             int32_t pos, int32_t win) {
  (void)s;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int kbase = 16 * block;
  const bf16 *kb = kvb, *vb = kvb + 16 * DH;
  // the block's live range for token 0 and token 7
  const int hi7 = pos + TOK - 1 - kbase;
  const int lo0 = win ? pos - (win - 1) - kbase : -16;
  if (hi7 < 0 || lo0 > 15)
    return;
  const BV ni = neg_identity();
  {
    OS os((bfp16ebs8 *)kf);
    for (int d = 0; d < DT; d++)
      for (int h = 0; h < 2; h++)
        put_tile2(os, os, ni, aie::load_v<64>(kb + d * 128 + h * 64));
  }
  // V once for all tokens: keys past P + 7 are not written yet and may hold
  // anything, so zero (a value shares its tile's exponent, and P = 0 must
  // not meet an Inf or NaN); keys a token must not see but that are written
  // stay, P = 0 masks them
  v_tiles(vb, vf, hi7, ni);
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 ov = {aie::broadcast<int8, 64>(1), ex};
  const BV ones(ov);
  for (int t = 0; t < TOK; t++) {
    const int hi = pos + t - kbase;
    const int lo = win ? hi - (win - 1) : -16;
    if (hi < 0 || lo > 15)
      continue;
    const uint8_t *qt = qb + t * QT;
    bf16 *mt = m + t * 16;
    float *yt = y + t * YT;
    if (lo <= 0 && hi >= 15)
      token_step<false>(qt, kf, vf, mt, yt, ni, ones, 0, 0);
    else
      token_step<true>(qt, kf, vf, mt, yt, ni, ones, half_bits(lo, hi, 0),
                       half_bits(lo, hi, 1));
  }
}

// y / (denominator + e^(sink - m)) as o_proj's x: per 128 columns (2 heads)
// the hi tiles [head][dim tile] of [8 tokens][8 dims], then the lo tiles
void att_fin(float *__restrict y, bf16 *__restrict m, bf16 *__restrict sinks,
             uint8_t *__restrict ot) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(aie::vector_decl_align) bf16 ih[QH][TOK], il[QH][TOK];
  for (int t = 0; t < TOK; t++) {
    // e^(sink - m) for the 8 heads, in 32 lanes
    aie::vector<bf16, 32> d = aie::concat(
        aie::sub(aie::load_v<16>(sinks), aie::load_v<16>(m + 16 * t)),
        aie::broadcast<bf16, 16>(-87.0f));
    d = aie::max(d, aie::broadcast<bf16, 32>(-87.0f));
    alignas(aie::vector_decl_align) bf16 e[32];
    aie::store_v(e, exp_bf16(d));
    for (int h = 0; h < QH; h++) {
      float v = 1.0f / (y[t * YT + DT * 64 + h * 8] + (float)e[h]);
      ih[h][t] = (bf16)v;
      il[h][t] = (bf16)(v - (float)ih[h][t]);
    }
  }
  const BV ni = neg_identity();
  alignas(aie::vector_decl_align) float g[64];
  for (int h = 0; h < QH; h++) {
    uint8_t *chunk = ot + (h / 2) * 2 * 16 * BLK + (h % 2) * DT * BLK;
    OS os((bfp16ebs8 *)chunk), ol((bfp16ebs8 *)(chunk + 16 * BLK));
    const VB vh = rows8(aie::load_v<8>(ih[h])),
             vl = rows8(aie::load_v<8>(il[h]));
    for (int d = 0; d < DT; d++) {
      for (int t = 0; t < TOK; t++)
        aie::store_v(g + t * 8, aie::load_v<8>(y + t * YT + d * 64 + h * 8));
      ACC a;
      a.from_vector(aie::load_v<64>(g));
      VB hv, lv;
      limbs(a, hv, lv);
      ACC n = aie::mul(hv, vh);
      n = aie::mac(n, lv, vh);
      n = aie::mac(n, hv, vl);
      BV hv2, lv2;
      split(n, ni, hv2, lv2);
      os << hv2;
      ol << lv2;
    }
  }
}

} // extern "C"
