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
// q tiles: bfp16 [token][8 dim tiles] of [8 heads][8 dims], scaled by 1/8.
// KV block: K bf16 [8 dim tiles][16 keys][8], keys after bias and RoPE,
//   then V bf16 [2 key halves][8 dim tiles][8 keys][8].
// m: bf16 [token][16], lanes 0-7 each head's running max, from its sink.
// y: f32 per token [9][8 heads][8], dim tiles, then the denominators.

#include "b8_common.h"

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int TOK = 8, DH = 64, QH = 8, DT = DH / 8;
constexpr int COS = 0, SIN = TOK * 32, BQ = 2 * TOK * 32;
constexpr int YT = (DT + 1) * 64; // a token's y
constexpr int BLK = 72;           // bytes of a bfp16 8 x 8 tile
constexpr int HALF = DT * BLK;    // a K or V block's tiles of one key half
constexpr float STALE = 8.0f;

// lane r * 8 + c is v[r]
inline VB rows8(aie::vector<bf16, 8> v) {
  aie::vector<bf16, 16> b = aie::concat(v, v);
  aie::vector<bf16, 32> c = aie::concat(b, b);
  return aie::transpose(aie::concat(c, c), 8, 8);
}

inline void put_tile(OS &os, VB v) {
  ACC a;
  a.from_vector(v);
  os << a.template to_vector<bfp16ebs8>();
}

// the keys j (0..15) of a block a token sees: lo <= j <= hi, as a mask of 16
// lanes and of 32 lanes (two heads)
struct Live {
  aie::mask<16> m16;
  aie::mask<32> m32;
};

inline Live live_keys(int lo, int hi) {
  const aie::vector<int16, 32> pos(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                                   14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                   12, 13, 14, 15);
  aie::mask<32> m = aie::ge(pos, (int16)lo) & aie::le(pos, (int16)hi);
  Live l;
  l.m32 = m;
  l.m16 = aie::mask<16>::from_uint32(m.to_uint32() & 0xFFFF);
  return l;
}

// one token's online-softmax step over its scores [8 heads][16 keys]: raw in
// bf16 for the maxima, and the float32 key halves lf, rf ([8 heads][8 keys])
// from which the maxima are subtracted before rounding. P and the corrections
// into s, the maxima in m.
inline void softmax_step(aie::vector<bf16, 128> raw, aie::vector<float, 64> lf,
                         aie::vector<float, 64> rf, bf16 *m, bf16 *s,
                         const Live &live) {
  const auto lowest = aie::broadcast<bf16, 16>(-0x1.FEp127f);
  const auto lo = aie::broadcast<bf16, 16>(-87.0f);
  const auto hi = aie::broadcast<bf16, 16>(88.0f);
  aie::vector<bf16, 128> masked;
#pragma clang loop unroll(full)
  for (int head = 0; head < 8; ++head)
    masked.insert(
        head, aie::select(lowest, raw.template extract<16>(head), live.m16));
  auto half_max = [](aie::vector<bf16, 64> v) {
    aie::vector<bf16, 64> t = aie::transpose(v, 4, 16);
    aie::vector<bf16, 32> a =
        aie::max(t.template extract<32>(0), t.template extract<32>(1));
    aie::vector<bf16, 16> b =
        aie::max(a.template extract<16>(0), a.template extract<16>(1));
    return aie::max(b.template extract<8>(0), b.template extract<8>(1));
  };
  aie::vector<bf16, 16> both =
      aie::concat(half_max(masked.template extract<64>(0)),
                  half_max(masked.template extract<64>(1)));
  aie::vector<bf16, 8> rowmax =
      aie::max(aie::filter_even(both, 4), aie::filter_odd(both, 4));
  aie::vector<bf16, 8> old_m = aie::load_v<8>(m);
  // a head's max moves only once a block passes it by STALE: P stays below
  // e^STALE, and most blocks then need no rescale
  aie::vector<bf16, 16> grow16 =
      aie::sub(rowmax.template grow<16>(), old_m.template grow<16>());
  aie::vector<bf16, 8> vmax =
      aie::select(old_m.template grow<16>(), rowmax.template grow<16>(),
                  aie::gt(grow16, aie::broadcast<bf16, 16>(STALE)))
          .template extract<8>(0);
  aie::vector<bf16, 32> corr = aie::concat(
      aie::clamp(aie::sub(old_m, vmax).template grow<16>(), lo, hi), lo);
  aie::accum<accfloat, 32> cf_acc;
  cf_acc.from_vector(exp_bf16(corr));
  aie::vector<float, 32> cf = cf_acc.template to_vector<float>();
  aie::store_v(m, vmax);
  aie::store_v(reinterpret_cast<float *>(s + 128), cf.template extract<8>(0));
  aie::vector<bf16, 64> per_head =
      aie::transpose(vmax.template grow_replicate<64>(), 8, 8);
  auto [heads03, heads47] = aie::interleave_zip(per_head, per_head, 8);
  aie::vector<bf16, 128> vm128 = aie::concat(heads03, heads47);
  const auto ones = aie::broadcast<bf16, 32>(1.0f);
#pragma clang loop unroll(full)
  for (int pair = 0; pair < 4; ++pair) {
    // heads 2 pair and 2 pair + 1, keys 0-15 each, in float32
    aie::vector<float, 32> f =
        aie::concat(aie::concat(lf.template extract<8>(2 * pair),
                                rf.template extract<8>(2 * pair)),
                    aie::concat(lf.template extract<8>(2 * pair + 1),
                                rf.template extract<8>(2 * pair + 1)));
    aie::accum<accfloat, 32> da;
    da.from_vector(f);
    da = aie::msc(da, vm128.template extract<32>(pair), ones);
    aie::vector<bf16, 32> d = aie::clamp(da.template to_vector<bf16>(),
                                         lo.template grow_replicate<32>(),
                                         hi.template grow_replicate<32>());
    aie::store_v(s + pair * 32, aie::select((bf16)0, exp_bf16(d), live.m32));
  }
}

// a V block as tiles [half][dim tile] of [8 dims][8 keys], keys outside lo..hi
// zeroed: a masked value would share its tile's exponent
inline void v_tiles(const bf16 *vb, uint8_t *vf, int lo, int hi) {
  OS os((bfp16ebs8 *)vf);
  for (int h = 0; h < 2; h++) {
    uint64_t bits = 0;
    for (int k = 0; k < 8; k++) {
      const int j = 8 * h + k;
      if (j >= lo && j <= hi)
        bits |= uint64_t{0xFF} << (8 * k);
    }
    const auto keep = aie::mask<64>::from_uint64(bits);
    for (int d = 0; d < DT; d++) {
      VB v = aie::select(aie::zeros<bf16, 64>(),
                         aie::load_v<64>(vb + (h * DT + d) * 64), keep);
      put_tile(os, aie::transpose(v, 8, 8));
    }
  }
}

} // namespace

extern "C" {

// q tiles from the core's q rows: bias, RoPE at P + t, then 1/8 (exact)
void att_q(bf16 *__restrict qr, bf16 *__restrict rw, uint8_t *__restrict qb) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(aie::vector_decl_align) bf16 q[QH * DH];
  OS os((bfp16ebs8 *)qb);
  for (int t = 0; t < TOK; t++) {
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
      put_tile(os, aie::load_v<64>(tile));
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

// key block `block` (keys 16 block ..) against the 8 tokens at pos + t;
// win > 0 keeps the last win keys of each token. kf, vf: 1152 B each.
void att_blk(uint8_t *__restrict qb, bf16 *__restrict kvb,
             uint8_t *__restrict kf, uint8_t *__restrict vf, bf16 *__restrict m,
             bf16 *__restrict s, float *__restrict y, int32_t block,
             int32_t pos, int32_t win) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int kbase = 16 * block;
  const bf16 *kb = kvb, *vb = kvb + 16 * DH;
  // the block's live range for token 0 and token 7
  const int hi7 = pos + TOK - 1 - kbase;
  const int lo0 = win ? pos - (win - 1) - kbase : -16;
  if (hi7 < 0 || lo0 > 15)
    return;
  {
    OS os((bfp16ebs8 *)kf);
    for (int h = 0; h < 2; h++)
      for (int d = 0; d < DT; d++)
        put_tile(os, aie::load_v<64>(kb + d * 128 + h * 64));
  }
  const v2int32 ex = {EXP1, EXP1};
  const v64bfp16ebs8 ov = {aie::broadcast<int8, 64>(1), ex};
  const BV ones(ov);
  for (int t = 0; t < TOK; t++) {
    const int hi = pos + t - kbase;
    const int lo = win ? hi - (win - 1) : 0;
    if (hi < 0 || lo > 15)
      continue;
    const Live live = live_keys(lo, hi);
    // scores [8 heads][16 keys]
    BS qa((const bfp16ebs8 *)(qb + t * DT * BLK));
    BS kl((const bfp16ebs8 *)kf), kr((const bfp16ebs8 *)(kf + HALF));
    ACC l = aie::zeros<accfloat, 64>(), r = l;
    for (int d = 0; d < DT; d++) {
      BV A, Bl, Br;
      qa >> A;
      kl >> Bl;
      kr >> Br;
      l = mma(l, A, Bl);
      r = mma(r, A, Br);
    }
    auto z = aie::interleave_zip(l.template to_vector<bf16>(),
                                 r.template to_vector<bf16>(), 8);
    softmax_step(aie::concat(z.first, z.second), l.template to_vector<float>(),
                 r.template to_vector<float>(), m + t * 16, s, live);
    v_tiles(vb, vf, lo, hi);
    // P's key halves as [8 heads][8 keys]
    aie::vector<bf16, 128> p = aie::load_v<128>(s);
    BV a0, a1;
    {
      ACC a;
      a.from_vector(aie::filter_even(p, 8));
      a0 = a.template to_vector<bfp16ebs8>();
      a.from_vector(aie::filter_odd(p, 8));
      a1 = a.template to_vector<bfp16ebs8>();
    }
    float *yt = y + t * YT;
    const float *cf = (const float *)(s + 128);
    bool moved = false;
    for (int h = 0; h < 8; h++)
      moved |= cf[h] < 1.0f;
    if (moved) {
      alignas(aie::vector_decl_align) bf16 chs[8], cls[8];
      for (int h = 0; h < 8; h++) {
        float c = cf[h];
        chs[h] = (bf16)c;
        cls[h] = (bf16)(c - (float)chs[h]);
      }
      const VB ch = rows8(aie::load_v<8>(chs)), cl = rows8(aie::load_v<8>(cls));
      for (int d = 0; d <= DT; d++) {
        ACC a;
        a.from_vector(aie::load_v<64>(yt + d * 64));
        VB hv, lv;
        limbs(a, hv, lv);
        ACC n = aie::mul(hv, ch);
        n = aie::mac(n, lv, ch);
        n = aie::mac(n, hv, cl);
        aie::store_v(yt + d * 64, n.template to_vector<float>());
      }
    }
    BS vl((const bfp16ebs8 *)vf), vr((const bfp16ebs8 *)(vf + HALF));
    for (int d = 0; d < DT; d++) {
      BV Bl, Br;
      vl >> Bl;
      vr >> Br;
      ACC a;
      a.from_vector(aie::load_v<64>(yt + d * 64));
      a = mma(a, a0, Bl);
      a = mma(a, a1, Br);
      aie::store_v(yt + d * 64, a.template to_vector<float>());
    }
    ACC a;
    a.from_vector(aie::load_v<64>(yt + DT * 64));
    a = mma(a, a0, ones);
    a = mma(a, a1, ones);
    aie::store_v(yt + DT * 64, a.template to_vector<float>());
  }
}

// y / (denominator + e^(sink - m)) as o_proj's x: bfp16 tiles [head][dim
// tile] of [8 tokens][8 dims]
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
  OS os((bfp16ebs8 *)ot);
  alignas(aie::vector_decl_align) float g[64];
  for (int h = 0; h < QH; h++) {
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
      os << n.template to_vector<bfp16ebs8>();
    }
  }
}

} // extern "C"
