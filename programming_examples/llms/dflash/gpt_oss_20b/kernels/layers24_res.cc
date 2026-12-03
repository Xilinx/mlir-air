// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The residual cores of layers24.py: core c holds token rows 4c .. 4c + 3 of
// h as float32 [4][2880] across the waves. Per wave: RMSNorm 1 (x1 rows out,
// once per QKV unit), + bo, + the 4 columns' O partials, RMSNorm 2, the
// router logits of its 4 rows (bf16 x2 . bf16 router + bias, float32, as
// plan_b8's rt_b8_blk), x2 rows out once per MoE unit, + the 4 columns' MoE
// sums, h out (the tap).
//
// PRM, the wave's way in, float32 words in 256-word stages: h0 (45; kept on
//   wave 0 only) | n1 bf16 (6) | bo (12) | n2 bf16 + router bias at bf16 2880
//   (6) | router [180 stages][16 dims][32 experts] bf16.
// A row piece out (to the join memtile): x [16 dim tiles][4 rows][8] float32
//   of 128 columns; the logits piece: [4 rows][32] float32, then zeros.
// A partial piece in (YR): [8 tokens][32] float32 of row block r, row group
//   rg of one column: dims rg 128 + 32 r ..; partial k of a wave arrives as
//   [4 r][nrg rg] pieces.

#include "b8_common.h"

namespace {

using namespace b8;

constexpr int D = 2880, STG = 256;
constexpr float EPS = 1e-5f;
// cnt words
enum { C_RS = 0, C_T = 8, C_LAY = 9 };

inline float rstd_of(const float *h) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  aie::accum<accfloat, 32> s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < D; i += 32) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(h + i));
    aie::vector<bf16, 32> hi = a.template to_vector<bf16>();
    aie::vector<bf16, 32> lo =
        aie::msc(a, hi, bf16(1.0f)).template to_vector<bf16>();
    s = aie::mac(s, hi, hi);
    s = aie::mac(s, hi, lo);
    s = aie::mac(s, hi, lo);
  }
  alignas(aie::vector_decl_align) float v[32];
  aie::store_v(v, s.template to_vector<float>());
  float m = 0;
  for (int i = 0; i < 32; i++)
    m += v[i];
  const float a = m / (float)D + EPS;
  float r = aie::invsqrt(a);
  // two Newton steps: r (1.5 - 0.5 a r^2)
  for (int i = 0; i < 2; i++)
    r = r * (1.5f - 0.5f * a * r * r);
  return r;
}

// x[t][d0 .. d0 + 32) = h rstd n, float32 to ~2^-24: rstd as two bf16 limbs
// times n (bf16, exact), then h's two limbs times g's
inline aie::vector<float, 32> normed(const float *h, const bf16 *n, float rs) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bf16 rh = (bf16)rs;
  const bf16 rl = (bf16)(rs - (float)rh);
  aie::vector<bf16, 32> nv = aie::load_v<32>(n);
  aie::accum<accfloat, 32> g = aie::mul(nv, rh);
  g = aie::mac(g, nv, rl);
  aie::vector<bf16, 32> gh = g.template to_vector<bf16>();
  aie::vector<bf16, 32> gl =
      aie::msc(g, gh, bf16(1.0f)).template to_vector<bf16>();
  aie::accum<accfloat, 32> a;
  a.from_vector(aie::load_v<32>(h));
  aie::vector<bf16, 32> hh = a.template to_vector<bf16>();
  aie::vector<bf16, 32> hl =
      aie::msc(a, hh, bf16(1.0f)).template to_vector<bf16>();
  aie::accum<accfloat, 32> x = aie::mul(hh, gh);
  x = aie::mac(x, hh, gl);
  x = aie::mac(x, hl, gh);
  x = aie::mac(x, hl, gl);
  return x.template to_vector<float>();
}

} // namespace

#define GLUE __attribute__((minsize))

extern "C" {

GLUE void res_init(int32_t *__restrict cnt, int32_t lay) { cnt[C_LAY] = lay; }

// stage k of h0: kept by the dispatch's first wave only
GLUE void res_h0(float *__restrict stg, float *__restrict h,
                 int32_t *__restrict cnt, int32_t k) {
  if (cnt[C_LAY] != 0)
    return;
  for (int i = 0; i < STG; i += 32)
    aie::store_v(h + STG * k + i, aie::load_v<32>(stg + i));
}

// the 4 rows' 1/rms into cnt (as float bits)
GLUE void res_rstd(float *__restrict h, int32_t *__restrict cnt) {
  float *r = (float *)(cnt + C_RS);
  for (int t = 0; t < 4; t++)
    r[t] = rstd_of(h + t * D);
}

// row piece k (128 columns) of RMSNorm(h) n, n from nw + 128 k
inline void xrow(const float *h, const bf16 *n, const int32_t *cnt, float *xr,
                 int k) {
  const float *r = (const float *)(cnt + C_RS);
  for (int t = 0; t < 4; t++)
    for (int v = 0; v < 4; v++) {
      const int d0 = 128 * k + 32 * v;
      alignas(aie::vector_decl_align) float tmp[32];
      if (d0 < D)
        aie::store_v(tmp, normed(h + t * D + d0, n + d0, r[t]));
      else
        aie::store_v(tmp, aie::zeros<float, 32>());
      for (int q = 0; q < 4; q++)
        aie::store_v(xr + (4 * v + q) * 32 + t * 8,
                     aie::load_v<8>(tmp + 8 * q));
    }
}

// an n1 stage (512 weights, 4 pieces) into n2's buffer, free until n2
// comes: a DMA buffer is released at the end of the block that takes it
GLUE void res_n1(float *__restrict stg, bf16 *__restrict n2) {
  const bf16 *s = (const bf16 *)stg;
  for (int i = 0; i < 2 * STG; i += 32)
    aie::store_v(n2 + i, aie::load_v<32>(s + i));
}

// x1 piece k from the n1 stage copied into n2's buffer
GLUE void res_x1(float *__restrict h, bf16 *__restrict n2,
                 int32_t *__restrict cnt, float *__restrict xr, int32_t k) {
  xrow(h, n2 + 128 * (k % 4) - 128 * k, cnt, xr, k);
}

// x2 piece k from the resident n2
GLUE void res_x2(float *__restrict h, bf16 *__restrict n2,
                 int32_t *__restrict cnt, float *__restrict xr, int32_t k) {
  xrow(h, n2, cnt, xr, k);
}

// h += bo, stage k (256 dims)
GLUE void res_bo(float *__restrict stg, float *__restrict h, int32_t k) {
  const int d0 = STG * k;
  if (d0 >= D)
    return;
  const int n = D - d0 < STG ? D - d0 : STG;
  for (int t = 0; t < 4; t++)
    for (int i = 0; i < n; i += 32) {
      aie::accum<accfloat, 32> a;
      a.from_vector(aie::load_v<32>(h + t * D + d0 + i));
      a = aie::add(a, aie::load_v<32>(stg + i));
      aie::store_v(h + t * D + d0 + i, a.template to_vector<float>());
    }
}

// n2 stage k into the resident n2 (bf16 [3072]: n2 then the router bias)
GLUE void res_n2(float *__restrict stg, bf16 *__restrict n2, int32_t k) {
  const bf16 *s = (const bf16 *)stg;
  for (int i = 0; i < 2 * STG; i += 32)
    aie::store_v(n2 + 2 * STG * k + i, aie::load_v<32>(s + i));
}

// h += partial piece k: [4 r][nrg] pieces per partial, tokens 4c .. 4c + 3
GLUE void res_add(float *__restrict yp, float *__restrict h, int32_t k,
                  int32_t c, int32_t nrg) {
  const int q = k % (4 * nrg);
  const int r = q / nrg, rg = q % nrg;
  const int d0 = 128 * rg + 32 * r;
  if (d0 >= D)
    return;
  for (int t = 0; t < 4; t++) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(h + t * D + d0));
    a = aie::add(a, aie::load_v<32>(yp + (4 * c + t) * 32));
    aie::store_v(h + t * D + d0, a.template to_vector<float>());
  }
}

// core A: rows 4-7 of a partial piece for core B, over the cascade
GLUE void res_fwd(float *__restrict yp, int32_t *__restrict cb) {
  float *d = (float *)cb;
  for (int i = 0; i < 128; i += 32)
    aie::store_v(d + i, aie::load_v<32>(yp + 128 + i));
}

// core B: h += the piece core A forwarded (rows 4-7 as rows 0-3)
GLUE void res_addc(int32_t *__restrict cb, float *__restrict h, int32_t k,
                   int32_t nrg) {
  const float *yp = (const float *)cb;
  const int q = k % (4 * nrg);
  const int r = q / nrg, rg = q % nrg;
  const int d0 = 128 * rg + 32 * r;
  if (d0 >= D)
    return;
  for (int t = 0; t < 4; t++) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(h + t * D + d0));
    a = aie::add(a, aie::load_v<32>(yp + t * 32));
    aie::store_v(h + t * D + d0, a.template to_vector<float>());
  }
}

// core A: T to core B; core B: T from core A
GLUE void res_tfwd(int32_t *__restrict cnt, int32_t *__restrict cb) {
  cb[0] = cnt[C_T];
}
GLUE void res_tget(int32_t *__restrict cb, int32_t *__restrict cnt) {
  cnt[C_T] = cb[0];
}

// logits [4][32] float32 = the router bias (bf16 at n2 + 2880)
GLUE void res_lg0(bf16 *__restrict n2, float *__restrict lg) {
  for (int t = 0; t < 4; t++)
    for (int e = 0; e < 32; e++)
      lg[t * 32 + e] = (float)n2[D + e];
}

// logits += x2[:, 16 k .. 16 k + 16) . router stage k ([16 dims][32] bf16),
// x2 = RMSNorm 2 as two bf16 limbs (the router's weights are bf16, so the
// logits are float32-accurate, as verify_b8's float64 routing)
GLUE void res_lg(float *__restrict h, bf16 *__restrict n2,
                 int32_t *__restrict cnt, float *__restrict stg,
                 float *__restrict lg, int32_t k) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *r = (const float *)(cnt + C_RS);
  const bf16 *w = (const bf16 *)stg;
  const int d0 = 16 * k;
  const int v0 = d0 & ~31, off = d0 - v0;
  for (int t = 0; t < 4; t++) {
    aie::accum<accfloat, 32> xa;
    xa.from_vector(normed(h + t * D + v0, n2 + v0, r[t]));
    alignas(aie::vector_decl_align) bf16 xh[32], xl[32];
    const aie::vector<bf16, 32> hv = xa.template to_vector<bf16>();
    aie::store_v(xh, hv);
    aie::store_v(xl, aie::msc(xa, hv, bf16(1.0f)).template to_vector<bf16>());
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(lg + t * 32));
    for (int i = 0; i < 16; i++) {
      const aie::vector<bf16, 32> wv = aie::load_v<32>(w + 32 * i);
      a = aie::mac(a, wv, xh[off + i]);
      a = aie::mac(a, wv, xl[off + i]);
    }
    aie::store_v(lg + t * 32, a.template to_vector<float>());
  }
}

// the logits piece out: [4][32] float32, then zeros
GLUE void res_lgout(float *__restrict lg, float *__restrict xr) {
  for (int i = 0; i < 128; i += 32)
    aie::store_v(xr + i, aie::load_v<32>(lg + i));
  for (int i = 128; i < 512; i += 32)
    aie::store_v(xr + i, aie::zeros<float, 32>());
}

// debug: the plan message into h (row 0's first 256 words)
GLUE void res_dbgplan(float *__restrict yp, float *__restrict h) {
  for (int i = 0; i < 256; i += 32)
    aie::store_v(h + i, aie::load_v<32>(yp + i));
}

// the plan message from the planner: T
GLUE void res_plan(float *__restrict yp, int32_t *__restrict cnt) {
  cnt[C_T] = ((const int32_t *)yp)[0];
}

} // extern "C"
