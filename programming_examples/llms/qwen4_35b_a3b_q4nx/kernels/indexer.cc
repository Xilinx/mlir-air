// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The sparse-attention indexer of a full-attention layer, as FastFlowLM
// computes it (FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_forward.cpp
// attn_block), float32:
//
//   raw_P = idx_k . x_P                       (the GEMV array, every token)
//   pool_b = rope(rms(mean(raw_4b .. raw_4b+3)) k_norm, 4 b)   (idx_pool)
//   q_h = rope(rms((idx_q . x)_h) q_norm, P), 4 heads          (idx_q)
//   score_b = sum_h relu(q_h . pool_b) / sqrt(128)             (idx_score)
//   the top IDX_TOPK pools of the nv = (P + 1) / 4 complete ones   (idx_select)
//
// The token attends to the keys of the selected pools and to the unfinished
// pool's (keys nv 4 .. P); while nv <= IDX_TOPK every pool is selected (the
// attention is dense). RoPE is NEOX on the first 64 of 128 dims, (i, i + 32),
// with the host's float32 cos / sin of the position.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "aie_kernels/aie_kernel_utils.h"
#include "f32_math.h"

using bf16 = bfloat16;

namespace {

constexpr int DH = 128, NH = 4, HALF = 32, TOPK = 512;
constexpr float EPS = 1e-6f;
using namespace f32_math;

inline fvec load_f(const bf16 *p) {
  aie::accum<accfloat, V> a;
  a.from_vector(aie::load_v<V>(p));
  return a.template to_vector<float>();
}

// y[0:DH] = rope(x * rsqrt(mean(x^2) + eps) * w), cs = [cos 32 | sin 32]
void norm_rope(float *__restrict y, const float *__restrict x,
               const float *__restrict w, const float *__restrict cs) {
  aie::accum<accfloat, V> a = aie::zeros<accfloat, V>();
  for (int i = 0; i < DH; i += V) {
    fvec v = aie::load_v<V>(x + i);
    a = aie::mac(a, v, v);
  }
  const fvec r = aie::broadcast<float, V>(rsqrt_f32(
      aie::reduce_add(a.template to_vector<float>()) * (1.0f / DH) + EPS));
  alignas(32) float t[DH];
  for (int i = 0; i < DH; i += V)
    aie::store_v(t + i,
                 fmul(fmul(aie::load_v<V>(x + i), r), aie::load_v<V>(w + i)));
  for (int i = 0; i < HALF; i += V) {
    fvec c = aie::load_v<V>(cs + i), s = aie::load_v<V>(cs + HALF + i);
    fvec x1 = aie::load_v<V>(t + i), x2 = aie::load_v<V>(t + HALF + i);
    aie::store_v(y + i, aie::sub(fmul(x1, c), fmul(x2, s)));
    aie::store_v(y + HALF + i, aie::add(fmul(x2, c), fmul(x1, s)));
  }
  for (int i = 2 * HALF; i < DH; i += V)
    aie::store_v(y + i, aie::load_v<V>(t + i));
}

// x = hi + lo + O(2^-16 |x|), hi and lo bf16
template <unsigned N>
inline void split(aie::vector<float, N> x, aie::vector<bf16, N> &hi,
                  aie::vector<bf16, N> &lo) {
  aie::accum<accfloat, N> a;
  a.from_vector(x);
  hi = a.template to_vector<bf16>();
  a.from_vector(hi);
  a.from_vector(aie::sub(x, a.template to_vector<float>()));
  lo = a.template to_vector<bf16>();
}

// count(u[0:nv] >= t), 16 at a time
inline int count_ge(const int32_t *__restrict u, int nv, int32_t t) {
  const aie::vector<int32_t, 16> tv = aie::broadcast<int32_t, 16>(t);
  int cnt = 0, i = 0;
  for (; i + 16 <= nv; i += 16)
    cnt += aie::ge(aie::load_v<16>(u + i), tv).count();
  for (; i < nv; i++)
    cnt += u[i] >= t;
  return cnt;
}

} // namespace

extern "C" {

// pool[0:DH] = the pool of four raw keys: raw float32 [4][DH], kw = [k_norm
// (DH) | cos (32) | sin (32)] at the pool's first position
void idx_pool(float *__restrict pool, float *__restrict raw,
              float *__restrict kw) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(32) float m[DH];
  const fvec q = aie::broadcast<float, V>(0.25f);
  for (int i = 0; i < DH; i += V) {
    fvec s = aie::add(
        aie::add(aie::load_v<V>(raw + i), aie::load_v<V>(raw + DH + i)),
        aie::add(aie::load_v<V>(raw + 2 * DH + i),
                 aie::load_v<V>(raw + 3 * DH + i)));
    aie::store_v(m + i, fmul(s, q));
  }
  norm_rope(pool, m, kw, kw + DH);
}

// q float32 [NH][DH] = the query heads: qr bf16 [NH DH] (idx_q . x), qw =
// [q_norm (DH) | cos (32) | sin (32)] at the token's position
void idx_q(float *__restrict q, bf16 *__restrict qr, float *__restrict qw) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(32) float h[DH];
  for (int j = 0; j < NH; j++) {
    for (int i = 0; i < DH; i += V)
      aie::store_v(h + i, load_f(qr + j * DH + i));
    norm_rope(q + j * DH, h, qw, qw + DH);
  }
}

// s[16 blk ..] = the scores of 16 pools, pools float32 [16][DH]. Eight pools
// at a time, the four heads' dot products are bf16 matrix products
// accumulated in float32 over the dims eight at a time: (4 heads x 8 dims) x
// (8 dims x 8 pools). Each float32 operand is split into bf16 hi + lo and the
// product taken as hi hi + hi lo + lo hi, about float32's precision (the
// lo lo term is below its rounding) at three bf16 products.
void idx_score(float *__restrict s, float *__restrict q,
               float *__restrict pools, int blk) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  using MM = aie::mmul<4, 8, 8, bf16, bf16, accfloat>;
  for (int g = 0; g < 16; g += 8) {
    const float *p = pools + g * DH;
    MM c;
    for (int k = 0; k < DH; k += 8) {
      // [4 heads][8 dims] and [8 pools][8 dims], each row 8 floats
      const aie::vector<float, 32> qa = aie::concat(
          aie::load_v<8>(q + k), aie::load_v<8>(q + DH + k),
          aie::load_v<8>(q + 2 * DH + k), aie::load_v<8>(q + 3 * DH + k));
      const aie::vector<float, 64> pa = aie::concat(
          aie::concat(aie::load_v<8>(p + k), aie::load_v<8>(p + DH + k),
                      aie::load_v<8>(p + 2 * DH + k),
                      aie::load_v<8>(p + 3 * DH + k)),
          aie::concat(
              aie::load_v<8>(p + 4 * DH + k), aie::load_v<8>(p + 5 * DH + k),
              aie::load_v<8>(p + 6 * DH + k), aie::load_v<8>(p + 7 * DH + k)));
      aie::vector<bf16, 32> qh, ql;
      split(qa, qh, ql);
      aie::vector<bf16, 64> ph, pl;
      split(pa, ph, pl);
      ph = aie::transpose(ph, 8, 8); // [8 dims][8 pools]
      pl = aie::transpose(pl, 8, 8);
      if (k == 0)
        c.mul(qh, ph);
      else
        c.mac(qh, ph);
      c.mac(qh, pl);
      c.mac(ql, ph);
    }
    // relu per head, then the heads summed in order, per pool
    const aie::vector<float, 32> r =
        aie::max(c.to_vector<float>(), aie::zeros<float, 32>());
    aie::vector<float, 8> t = aie::add(
        aie::add(aie::add(r.extract<8>(0), r.extract<8>(1)), r.extract<8>(2)),
        r.extract<8>(3));
    aie::store_v(s + 16 * blk + g,
                 aie::mul(t, 0.08838834764831845f).to_vector<float>());
  }
}

// sel[0:n] (n a multiple of 16) = 1 for the pools the token attends to: the
// top TOPK of s[0:nv] (scores >= 0), ties to the lower pool, and every pool
// from nv on; all of them while nv <= TOPK. s is scratch past nv.
void idx_select(uint8_t *__restrict sel, float *__restrict s, int nv, int n) {
  if (nv <= TOPK) {
    for (int i = 0; i < n; i++)
      sel[i] = 1;
    return;
  }
  // scores are >= 0: as int32 their order is the floats'. The largest t with
  // count(s >= t) >= TOPK, by bisection on the bit pattern.
  const int32_t *u = (const int32_t *)s;
  int32_t lo = 0, hi = 0x7f800000; // count(>= lo) >= TOPK > count(>= hi)
  while (hi - lo > 1) {
    const int32_t mid = lo + (hi - lo) / 2;
    if (count_ge(u, nv, mid) >= TOPK)
      lo = mid;
    else
      hi = mid;
  }
  // every score above lo, then the lowest pools at lo up to TOPK
  int room = TOPK - count_ge(u, nv, lo + 1);
  for (int i = 0; i < nv; i++) {
    uint8_t k = u[i] > lo;
    if (!k && u[i] == lo && room > 0) {
      k = 1;
      room--;
    }
    sel[i] = k;
  }
  for (int i = nv; i < n; i++)
    sel[i] = 1;
}

// The pool the token completes (L = P + 1 a multiple of 4), when the token
// selects: its last raw key u is this token's, so the host cannot have made
// its record. w is the indexer's weight block, float32 rows: the pool's
// three earlier raw keys in rows 2 .. 4, then [k_norm | cos | sin] at the
// pool's first position in rows 5 and 6.
void idx_pool_cur(float *__restrict cur, float *__restrict w,
                  bf16 *__restrict u, int L) {
  if (L % 4 || L / 4 <= TOPK)
    return;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  // the mean as idx_pool takes it, summed in its order, without a copy of
  // the four keys on the core's stack
  alignas(32) float m[DH];
  const fvec q = aie::broadcast<float, V>(0.25f);
  for (int i = 0; i < DH; i += V) {
    fvec s = aie::add(aie::add(aie::load_v<V>(w + 2 * DH + i),
                               aie::load_v<V>(w + 3 * DH + i)),
                      aie::add(aie::load_v<V>(w + 4 * DH + i), load_f(u + i)));
    aie::store_v(m + i, fmul(s, q));
  }
  norm_rope(cur, m, w + 5 * DH, w + 6 * DH);
}

// The wave's indexer core (qwen4_35b_a3b_q4nx_decode.py): pool block pb's
// scores, pools float32 [32][DH], while the token's complete pools number
// more than TOPK (L = P + 1, nv = L / 4); else nothing (every pool is
// selected). The pool the token completes is idx_pool_cur's cur.
void idx_score_blk(float *__restrict s, float *__restrict q,
                   float *__restrict cur, float *__restrict pools, int pb,
                   int L) {
  if (L / 4 <= TOPK)
    return;
  const int b = L / 4 - 1;
  if (L % 4 == 0 && b / 32 == pb)
    for (int i = 0; i < DH; i += V)
      aie::store_v(pools + (b % 32) * DH + i, aie::load_v<V>(cur + i));
  idx_score(s, q, pools, 2 * pb);
  idx_score(s, q, pools + 16 * DH, 2 * pb + 1);
}

// idx_select at the token's L = P + 1
void idx_select_at(uint8_t *__restrict sel, float *__restrict s, int L, int n) {
  idx_select(sel, s, L / 4, n);
}

} // extern "C"
