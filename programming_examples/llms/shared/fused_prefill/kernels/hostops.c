// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host side of the fused prefill: conversions between float32 activations and
// the device's bf16 layouts, and the elementwise ops between GEMMs. Row loops
// run on up to NT threads, no more than the CPUs the process may use (more
// would only take turns on them); rows are independent, so results do not
// depend on the count.
#include <omp.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef NT
#define NT 4
#endif

static int row_threads(void) {
  int p = omp_get_num_procs();
  return p < NT ? (p > 0 ? p : 1) : NT;
}

// round to nearest even; NaN not handled
static inline uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// x [t, K] f32 -> dst [HR][K/TK][TM][TK] bf16, the GEMM's A layout; a K
// that is not a whole number of steps is zero-padded to one
void tile_a(const float *x, int t, int K, int TM, int TK, uint16_t *dst) {
  int ks = (K + TK - 1) / TK;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    int ty = r / TM, i = r % TM;
    const float *src = x + (long)r * K;
    for (int s = 0; s < ks; s++) {
      uint16_t *d = dst + (((long)ty * ks + s) * TM + i) * TK;
      const float *xs = src + s * TK;
      for (int k = 0; k < TK; k++)
        d[k] = s * TK + k < K ? f2bf(xs[k]) : 0;
    }
  }
}

// src [rows, ld] bf16 -> dst [rows, n] f32
void bf16_to_f32(const uint16_t *src, int rows, int ld, int n, float *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < rows; r++) {
    const uint16_t *s = src + (long)r * ld;
    float *d = dst + (long)r * n;
    for (int j = 0; j < n; j++) {
      uint32_t u = (uint32_t)s[j] << 16;
      memcpy(d + j, &u, 4);
    }
  }
}

#include <math.h>

// sum of squares in 16 fixed lanes: vectorizes, and the order does not depend
// on the pointer's alignment
static inline float sumsq(const float *a, int n) {
  float acc[16] = {0};
  int j = 0;
  for (; j + 16 <= n; j += 16)
    for (int l = 0; l < 16; l++)
      acc[l] += a[j + l] * a[j + l];
  float s = 0.f;
  for (int l = 0; l < 16; l++)
    s += acc[l];
  for (; j < n; j++)
    s += a[j] * a[j];
  return s;
}

// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * (w ? w : 1); rows of n
void rms(const float *x, int rows, int n, const float *w, float eps, float *y) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < rows; r++) {
    const float *a = x + (long)r * n;
    float *o = y + (long)r * n;
    float inv = 1.f / sqrtf(sumsq(a, n) / n + eps);
    if (w)
      for (int j = 0; j < n; j++)
        o[j] = a[j] * inv * w[j];
    else
      for (int j = 0; j < n; j++)
        o[j] = a[j] * inv;
  }
}

// x [n] f32 -> dst [n] bf16 (rounded to nearest even)
void f32_to_bf16(const float *x, long n, uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (long i = 0; i < n; i++)
    dst[i] = f2bf(x[i]);
}

// x rounded to bf16 in place, kept as f32
void round_bf16(float *x, long n) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (long i = 0; i < n; i++) {
    uint32_t u = (uint32_t)f2bf(x[i]) << 16;
    memcpy(x + i, &u, 4);
  }
}

// y = res + rms(x) * w
void add_rms(const float *res, const float *x, int rows, int n, const float *w,
             float eps, float *y) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < rows; r++) {
    const float *a = x + (long)r * n, *b = res + (long)r * n;
    float *o = y + (long)r * n;
    float inv = 1.f / sqrtf(sumsq(a, n) / n + eps);
    for (int j = 0; j < n; j++)
      o[j] = b[j] + a[j] * inv * w[j];
  }
}

// x [T, H, dh] in place: half-split rotary on the first rot dims; cs/sn [T,
// rot/2]
void rope(float *x, int T, int H, int dh, int rot, const float *cs,
          const float *sn) {
  int h = rot / 2;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int t = 0; t < T; t++)
    for (int k = 0; k < H; k++) {
      float *v = x + ((long)t * H + k) * dh;
      const float *c = cs + (long)t * h, *s = sn + (long)t * h;
      for (int i = 0; i < h; i++) {
        float a = v[i], b = v[i + h];
        v[i] = a * c[i] - b * s[i];
        v[i + h] = b * c[i] + a * s[i];
      }
    }
}

static inline float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// dst (tiled A, K = n) = bf16(g * u), g / u bf16 [t, ld*] (GLU: gate already
// GELU'd)
void glu_tile(const uint16_t *g, int ldg, const uint16_t *u, int ldu, int t,
              int n, int TM, int TK, uint16_t *dst) {
  int ks = n / TK;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    int ty = r / TM, i = r % TM;
    for (int s = 0; s < ks; s++) {
      uint16_t *d = dst + (((long)ty * ks + s) * TM + i) * TK;
      const uint16_t *gs = g + (long)r * ldg + s * TK,
                     *us = u + (long)r * ldu + s * TK;
      for (int k = 0; k < TK; k++)
        d[k] = f2bf(bf2f(gs[k]) * bf2f(us[k]));
    }
  }
}

// dst (tiled A, K = n) = bf16(g * p), g bf16 [t, ldg], p f32 [t, n]
void mul_tile(const uint16_t *g, int ldg, const float *p, int t, int n, int TM,
              int TK, uint16_t *dst) {
  int ks = n / TK;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    int ty = r / TM, i = r % TM;
    for (int s = 0; s < ks; s++) {
      uint16_t *d = dst + (((long)ty * ks + s) * TM + i) * TK;
      const uint16_t *gs = g + (long)r * ldg + s * TK;
      const float *ps = p + (long)r * n + s * TK;
      for (int k = 0; k < TK; k++)
        d[k] = f2bf(bf2f(gs[k]) * ps[k]);
    }
  }
}

// q [T, H, dh] f32 -> dst [H, M, dh] bf16 = bf16(q * scale), rows T..M zeroed
void q_pack(const float *q, int T, int H, int dh, int M, float scale,
            uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int k = 0; k < H; k++) {
    uint16_t *d = dst + (long)k * M * dh;
    for (int t = 0; t < T; t++) {
      const float *s = q + ((long)t * H + k) * dh;
      for (int i = 0; i < dh; i++)
        d[(long)t * dh + i] = f2bf(s[i] * scale);
    }
    memset(d + (long)T * dh, 0, (size_t)(M - T) * dh * 2);
  }
}

// one row of the GEMM's A layout: row r of dst [HR][K/TK][TM][TK]
static inline uint16_t *a_row(uint16_t *dst, int r, int s, int ks, int TM,
                              int TK) {
  return dst + (((long)(r / TM) * ks + s) * TM + r % TM) * TK;
}

// a K that is not a whole number of steps is zero-padded to one
static void tile_row(const float *x, int K, int r, int TM, int TK,
                     uint16_t *dst) {
  int ks = (K + TK - 1) / TK;
  for (int s = 0; s < ks; s++) {
    uint16_t *d = a_row(dst, r, s, ks, TM, TK);
    for (int k = 0; k < TK; k++)
      d[k] = s * TK + k < K ? f2bf(x[s * TK + k]) : 0;
  }
}

// e^x, to ~1e-5 relative, in operations the loops around it vectorize (no
// libm call, floorf or fminf): 2^(x log2 e) as 2^i times a degree-6 Taylor
// polynomial of 2^f
static inline float exp_fast(float x) {
  x = x < -87.f ? -87.f : x > 88.f ? 88.f : x;
  float t = x * 1.44269504f;
  int32_t i = (int32_t)t;
  i -= t < (float)i; // floor: the conversion truncates
  float f = t - (float)i;
  float p = 1.5403530e-4f;
  p = p * f + 1.3333558e-3f;
  p = p * f + 9.6181291e-3f;
  p = p * f + 5.5504109e-2f;
  p = p * f + 2.4022651e-1f;
  p = p * f + 6.9314718e-1f;
  p = p * f + 1.f;
  union {
    int32_t i;
    float f;
  } s = {(i + 127) << 23};
  return p * s.f;
}

// one run of gpt-oss's clamped SwiGLU, its own function so the restrict
// pointers let it vectorize (with -fno-trapping-math, which lets the clamps
// become selects)
static void oss_glu_run(const uint16_t *restrict gs,
                        const uint16_t *restrict us, const float *restrict gb,
                        const float *restrict ub, int len,
                        float *restrict out) {
  for (int c = 0; c < len; c++) {
    float g = bf2f(gs[c]) + gb[c];
    float u = bf2f(us[c]) + ub[c];
    g = g < 7.f ? g : 7.f;
    u = u < -7.f ? -7.f : u > 7.f ? 7.f : u;
    out[c] = g / (1.f + exp_fast(-1.702f * g)) * (u + 1.f);
  }
}

// gpt-oss's clamped SwiGLU from its gate | up GEMM, gu bf16 [t, ldg] holding
// gate and up in turns of 128 columns: with g = min(gate + gb, 7) and u =
// clamp(up + ub, -7, 7), dst (tiled A, K = n zero-padded to whole steps) =
// bf16(g sigmoid(1.702 g) (u + 1))
void oss_glu_tile(const uint16_t *gu, int ldg, const float *gb, const float *ub,
                  int t, int n, int TM, int TK, uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    float row[n];
    const uint16_t *src = gu + (long)r * ldg;
    for (int j0 = 0; j0 < n; j0 += 128)
      oss_glu_run(src + 2 * j0, src + 2 * j0 + 128, gb + j0, ub + j0,
                  n - j0 < 128 ? n - j0 : 128, row + j0);
    tile_row(row, n, r, TM, TK, dst);
  }
}

// out[rows[i]] += w[i] (y[i] + b) for i < t: y bf16 [t, ldy] (columns [0,
// n)), out f32 [*, ldo]; the rows are distinct (an expert's tokens)
void scatter_add_rows(float *out, int ldo, const uint16_t *y, int ldy,
                      const int64_t *rows, const float *w, const float *b,
                      int t, int n) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int i = 0; i < t; i++) {
    float *o = out + rows[i] * ldo;
    const uint16_t *yi = y + (long)i * ldy;
    const float wi = w[i];
    for (int j = 0; j < n; j++)
      o[j] += wi * (bf2f(yi[j]) + b[j]);
  }
}

// scatter_add_rows for nj jobs in turn, in one parallel region: job j's t[j]
// rows of y[j] (an address) to rows + r0[j] with weights w + r0[j]. A job's
// rows are distinct; jobs may share rows, so each finishes before the next
// (the sums in the order of the single calls)
void scatter_add_rows_n(float *out, int ldo, int ldy, const float *b, int n,
                        int nj, const int64_t *y, const int64_t *rows,
                        const float *w, const int64_t *r0, const int32_t *t) {
#pragma omp parallel num_threads(row_threads())
  for (int j = 0; j < nj; j++) {
    const uint16_t *yj = (const uint16_t *)(intptr_t)y[j];
#pragma omp for schedule(static)
    for (int i = 0; i < t[j]; i++) {
      float *o = out + rows[r0[j] + i] * ldo;
      const uint16_t *yi = yj + (long)i * ldy;
      const float wi = w[r0[j] + i];
      for (int k = 0; k < n; k++)
        o[k] += wi * (bf2f(yi[k]) + b[k]);
    }
  }
}

// dst (tiled A, K = n) = bf16(rms(x) * w)
void rms_tile(const float *x, int t, int n, const float *w, float eps, int TM,
              int TK, uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    const float *a = x + (long)r * n;
    float row[n];
    float inv = 1.f / sqrtf(sumsq(a, n) / n + eps);
    for (int j = 0; j < n; j++)
      row[j] = a[j] * inv * w[j];
    tile_row(row, n, r, TM, TK, dst);
  }
}

// x += post ? rms(c) * post : c, c bf16 [t, ldc]; then, if w, dst (tiled A)
// = bf16(rms(x) * w). With scale != 1, c is first bf16(c * scale).
void add_rms_tile_s(float *x, const uint16_t *c, int ldc, const float *post,
                    float eps, int t, int n, const float *w, int TM, int TK,
                    uint16_t *dst, float scale) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    float *a = x + (long)r * n;
    float row[n];
    const uint16_t *cr = c + (long)r * ldc;
    for (int j = 0; j < n; j++)
      row[j] = bf2f(cr[j]);
    if (scale != 1.f)
      for (int j = 0; j < n; j++)
        row[j] = bf2f(f2bf(row[j] * scale));
    if (post) {
      float inv = 1.f / sqrtf(sumsq(row, n) / n + eps);
      for (int j = 0; j < n; j++)
        a[j] += row[j] * inv * post[j];
    } else {
      for (int j = 0; j < n; j++)
        a[j] += row[j];
    }
    if (w) {
      float inv = 1.f / sqrtf(sumsq(a, n) / n + eps);
      for (int j = 0; j < n; j++)
        row[j] = a[j] * inv * w[j];
      tile_row(row, n, r, TM, TK, dst);
    }
  }
}

void add_rms_tile(float *x, const uint16_t *c, int ldc, const float *post,
                  float eps, int t, int n, const float *w, int TM, int TK,
                  uint16_t *dst) {
  add_rms_tile_s(x, c, ldc, post, eps, t, n, w, TM, TK, dst, 1.f);
}

// dst [t, n] bf16 = bf16(src - row), src bf16 [t, n], row f32 [n]
void sub_row_bf16(const uint16_t *src, int t, int n, const float *row,
                  uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    const uint16_t *s = src + (long)r * n;
    uint16_t *d = dst + (long)r * n;
    for (int j = 0; j < n; j++)
      d[j] = f2bf(bf2f(s[j]) - row[j]);
  }
}

// dst (tiled A, K = n) = bf16(layernorm(x) * w + b)
void ln_tile(const float *x, int t, int n, const float *w, const float *b,
             float eps, int TM, int TK, uint16_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    const float *a = x + (long)r * n;
    float row[n];
    float acc[16] = {0};
    int j = 0;
    for (; j + 16 <= n; j += 16)
      for (int l = 0; l < 16; l++)
        acc[l] += a[j + l];
    float mean = 0.f;
    for (int l = 0; l < 16; l++)
      mean += acc[l];
    for (; j < n; j++)
      mean += a[j];
    mean /= n;
    for (j = 0; j < n; j++)
      row[j] = a[j] - mean;
    float inv = 1.f / sqrtf(sumsq(row, n) / n + eps);
    for (j = 0; j < n; j++)
      row[j] = row[j] * inv * w[j] + b[j];
    tile_row(row, n, r, TM, TK, dst);
  }
}

// exp in vectorizable arithmetic (Cody-Waite reduction, degree-6 Taylor on
// |r| <= ln2 / 2: relative error ~2e-7), so the GELU loop vectorizes without
// -ffast-math
static inline float vexp(float x) {
  x = x < -87.f ? -87.f : (x > 88.f ? 88.f : x);
  float n = rintf(x * 1.44269504f);
  float r = x - n * 0.693145752f;
  r = r - n * 1.42860677e-6f;
  float p = 1.f / 720;
  p = p * r + 1.f / 120;
  p = p * r + 1.f / 24;
  p = p * r + 1.f / 6;
  p = p * r + 0.5f;
  p = p * r + 1.f;
  p = p * r + 1.f;
  int32_t e = ((int32_t)n + 127) << 23;
  float sc;
  memcpy(&sc, &e, 4);
  return p * sc;
}

// dst (tiled A, K = n) = bf16(gelu(g + bias)), g bf16 [t, ldg]; gelu is the
// tanh form, 0.5 v (1 + tanh(u)) = v * sigmoid(2 u)
void bias_gelu_tile(const uint16_t *g, int ldg, const float *bias, int t, int n,
                    int TM, int TK, uint16_t *dst) {
  int ks = n / TK;
  const float c = 0.7978845608f; // sqrt(2 / pi)
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    int ty = r / TM, i = r % TM;
    for (int s = 0; s < ks; s++) {
      uint16_t *d = dst + (((long)ty * ks + s) * TM + i) * TK;
      const uint16_t *gs = g + (long)r * ldg + s * TK;
      const float *bs = bias + s * TK;
      float y[TK];
      for (int k = 0; k < TK; k++) {
        float v = bf2f(gs[k]) + bs[k];
        float u = c * (v + 0.044715f * v * v * v);
        y[k] = v / (1.f + vexp(-2.f * u));
      }
      for (int k = 0; k < TK; k++)
        d[k] = f2bf(y[k]);
    }
  }
}

// erf(x) by Abramowitz and Stegun 7.1.26 (absolute error <= 1.5e-7)
static inline float verf(float x) {
  float a = fabsf(x);
  float t = 1.f / (1.f + 0.3275911f * a);
  float p = 1.061405429f;
  p = p * t - 1.453152027f;
  p = p * t + 1.421413741f;
  p = p * t - 0.284496736f;
  p = p * t + 0.254829592f;
  float y = 1.f - p * t * vexp(-a * a);
  return x < 0.f ? -y : y;
}

// bias_gelu_tile with gelu in its erf form, 0.5 v (1 + erf(v / sqrt(2)))
void bias_gelu_erf_tile(const uint16_t *g, int ldg, const float *bias, int t,
                        int n, int TM, int TK, uint16_t *dst) {
  int ks = n / TK;
  const float c = 0.7071067812f; // 1 / sqrt(2)
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    int ty = r / TM, i = r % TM;
    for (int s = 0; s < ks; s++) {
      uint16_t *d = dst + (((long)ty * ks + s) * TM + i) * TK;
      const uint16_t *gs = g + (long)r * ldg + s * TK;
      const float *bs = bias + s * TK;
      float y[TK];
      for (int k = 0; k < TK; k++) {
        float v = bf2f(gs[k]) + bs[k];
        y[k] = 0.5f * v * (1.f + verf(v * c));
      }
      for (int k = 0; k < TK; k++)
        d[k] = f2bf(y[k]);
    }
  }
}

// dst bf16 [t, ldd] = bf16(gelu(g + bias)), g bf16 [t, ldg], gelu in its
// erf form, columns [0, n)
void bias_gelu_erf_rows(const uint16_t *g, int ldg, const float *bias, int t,
                        int n, uint16_t *dst, int ldd) {
  const float c = 0.7071067812f; // 1 / sqrt(2)
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    const uint16_t *gs = g + (long)r * ldg;
    uint16_t *d = dst + (long)r * ldd;
    for (int k = 0; k < n; k++) {
      float v = bf2f(gs[k]) + bias[k];
      d[k] = f2bf(0.5f * v * (1.f + verf(v * c)));
    }
  }
}

#ifdef __AVX512F__
// 16 bf16 -> f32, and f32 -> 16 bf16 rounded as f2bf
static inline __m512 ld_bf16x16(const uint16_t *p) {
  __m512i u = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
}

static inline void st_bf16x16(uint16_t *p, __m512 v) {
  __m512i u = _mm512_castps_si512(v);
  __m512i odd =
      _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  u = _mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7FFF)));
  _mm256_storeu_si256((__m256i *)p,
                      _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

// one head of src + bias into v, dh / 16 vectors
static inline void head_in(const uint16_t *s, int dh, const float *bias,
                           __m512 *v) {
  for (int j = 0; j < dh / 16; j++) {
    v[j] = ld_bf16x16(s + 16 * j);
    if (bias)
      v[j] = _mm512_add_ps(v[j], _mm512_loadu_ps(bias + 16 * j));
  }
}
#endif

// nh heads of dh at column col0 of src bf16 [t, ld]: + bias, rms with norm
// (if given), half-split rotary on the first rot dims, * scale, to bf16
// dst[h * hs + r * rs + i]
void head_post(const uint16_t *src, int ld, int t, int col0, int nh, int dh,
               const float *bias, const float *norm, float eps, const float *cs,
               const float *sn, int rot, float scale, uint16_t *dst, long hs,
               long rs) {
  int hr = rot / 2;
#ifdef __AVX512F__
  if (dh % 16 == 0 && dh <= 512 && hr % 16 == 0) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
    for (int r = 0; r < t; r++) {
      const uint16_t *row = src + (long)r * ld + col0;
      const float *c = hr ? cs + (long)r * hr : 0;
      const float *sv = hr ? sn + (long)r * hr : 0;
      float inv[nh + 16];
      __m512 v[32];
      if (norm) {
        // the last 16-head group reads past nh: keep that tail benign
        for (int h = nh; h < nh + 16; h++)
          inv[h] = 1.f;
        // every head's sum of squares, then the factors 16 heads at a time:
        // one head's reduction, square root and division in a row would
        // stall on each other
        for (int h = 0; h < nh; h++) {
          head_in(row + h * dh, dh, bias ? bias + col0 + h * dh : 0, v);
          __m512 acc = _mm512_setzero_ps();
          for (int j = 0; j < dh / 16; j++)
            acc = _mm512_add_ps(acc, _mm512_mul_ps(v[j], v[j]));
          inv[h] = _mm512_reduce_add_ps(acc);
        }
        for (int h = 0; h < nh; h += 16) {
          __m512 x = _mm512_div_ps(_mm512_loadu_ps(inv + h),
                                   _mm512_set1_ps((float)dh));
          x = _mm512_sqrt_ps(_mm512_add_ps(x, _mm512_set1_ps(eps)));
          _mm512_storeu_ps(inv + h, _mm512_div_ps(_mm512_set1_ps(1.f), x));
        }
      }
      for (int h = 0; h < nh; h++) {
        int n = dh / 16, n2 = hr / 16;
        head_in(row + h * dh, dh, bias ? bias + col0 + h * dh : 0, v);
        if (norm) {
          __m512 iv = _mm512_set1_ps(inv[h]);
          for (int j = 0; j < n; j++)
            v[j] = _mm512_mul_ps(_mm512_mul_ps(v[j], iv),
                                 _mm512_loadu_ps(norm + 16 * j));
        }
        for (int j = 0; j < n2; j++) {
          __m512 a = v[j], b = v[j + n2];
          __m512 cj = _mm512_loadu_ps(c + 16 * j);
          __m512 sj = _mm512_loadu_ps(sv + 16 * j);
          v[j] = _mm512_sub_ps(_mm512_mul_ps(a, cj), _mm512_mul_ps(b, sj));
          v[j + n2] = _mm512_add_ps(_mm512_mul_ps(b, cj), _mm512_mul_ps(a, sj));
        }
        uint16_t *d = dst + h * hs + r * rs;
        for (int j = 0; j < n; j++)
          st_bf16x16(d + 16 * j, _mm512_mul_ps(v[j], _mm512_set1_ps(scale)));
      }
    }
    return;
  }
#endif
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++) {
    float v[dh];
    for (int h = 0; h < nh; h++) {
      const uint16_t *s = src + (long)r * ld + col0 + h * dh;
      for (int i = 0; i < dh; i++)
        v[i] = bf2f(s[i]) + (bias ? bias[col0 + h * dh + i] : 0.f);
      if (norm) {
        float inv = 1.f / sqrtf(sumsq(v, dh) / dh + eps);
        for (int i = 0; i < dh; i++)
          v[i] = v[i] * inv * norm[i];
      }
      if (rot) {
        const float *c = cs + (long)r * hr, *sv = sn + (long)r * hr;
        for (int i = 0; i < hr; i++) {
          float a = v[i], b = v[i + hr];
          v[i] = a * c[i] - b * sv[i];
          v[i + hr] = b * c[i] + a * sv[i];
        }
      }
      uint16_t *d = dst + h * hs + r * rs;
      for (int i = 0; i < dh; i++)
        d[i] = f2bf(v[i] * scale);
    }
  }
}

// offset of (i, j) in a tile of rows x cols as the attention cores write
// it, [cols / 8][rows / 8][8][8]
static inline long t8(int i, int j, int rows) {
  return ((long)(j >> 3) * (rows >> 3) + (i >> 3)) * 64 + (i & 7) * 8 + (j & 7);
}

// o [nh][M / tq] tiles of tq x dh, as the attention cores write them, into
// heads [h0, h0 + nh) of dst (tiled A, K)
void o_tile(const uint16_t *o, int t, int nh, int dh, int M, int tq, int h0,
            int K, int TM, int TK, uint16_t *dst) {
  int ks = K / TK;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++)
    for (int h = 0; h < nh; h++) {
      const uint16_t *b = o + (long)h * M * dh + (long)(r / tq) * tq * dh;
      for (int i0 = 0; i0 < dh; i0 += TK < dh ? TK : dh) {
        int col = (h0 + h) * dh + i0, n = TK < dh ? TK : dh;
        uint16_t *d = a_row(dst, r, col / TK, ks, TM, TK) + col % TK;
        for (int i = i0; i < i0 + n; i += 8)
          memcpy(d + i - i0, b + t8(r % tq, i, tq), 16);
      }
    }
}

// o [nh][M][dh] in 8x8 blocks, per head [M/8][dh/8] each row-major, into
// heads [h0, h0 + nh) of dst (tiled A, K)
void o_tiles(const uint16_t *o, int t, int nh, int dh, int M, int h0, int K,
             int TM, int TK, uint16_t *dst) {
  int ks = K / TK;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int r = 0; r < t; r++)
    for (int h = 0; h < nh; h++) {
      const uint16_t *b = o + ((long)h * M + (r & ~7)) * dh + (r & 7) * 8;
      for (int i = 0; i < dh; i += 8) {
        int col = (h0 + h) * dh + i;
        memcpy(a_row(dst, r, col / TK, ks, TM, TK) + col % TK, b + i * 8, 16);
      }
    }
}

// bfp16ebs8, the cores' native matmul operand: per 8 values one exponent byte
// (127 + the largest value's exponent) and 8 int8 mantissas, value * 2^(6 -
// exponent) rounded to even. A mantissa that rounds to 128 moves the group up
// an exponent, as the cores' own conversion does.
static inline void bfp_group(const uint16_t *src, long cs, uint8_t *dst) {
  uint32_t b[8], emax = 0; // biased exponents; 0 for zeros
  for (int i = 0; i < 8; i++) {
    b[i] = src[i * cs];
    uint32_t e = (b[i] >> 7) & 0xFF;
    emax = e > emax ? e : emax;
  }
  if (emax < 8) { // zeros and values too small to keep
    memset(dst, 0, 9);
    return;
  }
  float x[8], m[8], top = 0.f;
  // 2^(6 - (emax - 127)), from its bits
  uint32_t sb = (260u - emax) << 23;
  float sc;
  memcpy(&sc, &sb, 4);
  for (int i = 0; i < 8; i++) {
    uint32_t u = b[i] << 16;
    memcpy(x + i, &u, 4);
    m[i] = __builtin_rintf(x[i] * sc);
    float a = __builtin_fabsf(m[i]);
    top = a > top ? a : top;
  }
  if (top > 127.f) {
    emax++;
    sc *= 0.5f;
    for (int i = 0; i < 8; i++)
      m[i] = __builtin_rintf(x[i] * sc);
  }
  dst[0] = (uint8_t)emax;
  for (int i = 0; i < 8; i++)
    dst[1 + i] = (uint8_t)(int8_t)m[i];
}

// an 8x8 block, row g = src[g * rs + c * cs]: 72 bytes. bfp_group on each
// row, with the rows in the vector lanes.
static void bfp_block(const uint16_t *src, long rs, long cs, uint8_t *dst) {
  uint32_t b[8][8];
  int32_t emax[8] = {0};
  float x[8][8], m[8][8], sc[8], top[8] = {0};
  for (int c = 0; c < 8; c++)
    for (int g = 0; g < 8; g++) {
      b[c][g] = src[g * rs + c * cs];
      int32_t e = (b[c][g] >> 7) & 0xFF;
      emax[g] = e > emax[g] ? e : emax[g];
    }
  for (int g = 0; g < 8; g++) {
    uint32_t sb = (uint32_t)(260 - emax[g]) << 23;
    memcpy(sc + g, &sb, 4);
  }
  for (int c = 0; c < 8; c++)
    for (int g = 0; g < 8; g++) {
      uint32_t u = b[c][g] << 16;
      memcpy(&x[c][g], &u, 4);
      m[c][g] = __builtin_rintf(x[c][g] * sc[g]);
      float a = __builtin_fabsf(m[c][g]);
      top[g] = a > top[g] ? a : top[g];
    }
  for (int g = 0; g < 8; g++) {
    uint8_t *d = dst + 9 * g;
    if (emax[g] < 8) {
      memset(d, 0, 9);
      continue;
    }
    int up = top[g] > 127.f;
    d[0] = (uint8_t)(emax[g] + up);
    for (int c = 0; c < 8; c++)
      d[1 + c] = (uint8_t)(int8_t)(up ? __builtin_rintf(x[c][g] * sc[g] * 0.5f)
                                      : m[c][g]);
  }
}

// kv_rec in bfp16: per lkp-row block the K blocks [dh/8][lkp/8] (rows key)
// then the V blocks [dh/8][lkp/8] transposed (rows d); rows past t are zero
void kv_rec_bfp(const uint16_t *k, const uint16_t *v, int ld, int c0, int t,
                int dh, int lkp, uint8_t *dst) {
  int nb = (t + lkp - 1) / lkp;
  long half = 72L * (dh / 8) * (lkp / 8);
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int b = 0; b < nb; b++) {
    uint16_t kt[lkp * dh], vt[lkp * dh];
    for (int i = 0; i < lkp; i++) {
      int r = b * lkp + i;
      if (r < t) {
        memcpy(kt + i * dh, k + (long)r * ld + c0, dh * 2);
        memcpy(vt + i * dh, v + (long)r * ld + c0, dh * 2);
      } else {
        memset(kt + i * dh, 0, dh * 2);
        memset(vt + i * dh, 0, dh * 2);
      }
    }
    uint8_t *kd_ = dst + b * 2 * half, *vd = kd_ + half;
    for (int x = 0; x < dh / 8; x++)
      for (int y = 0; y < lkp / 8; y++) {
        bfp_block(kt + y * 8 * dh + x * 8, dh, 1,
                  kd_ + 72 * (x * (lkp / 8) + y));
        bfp_block(vt + y * 8 * dh + x * 8, 1, dh,
                  vd + 72 * (x * (lkp / 8) + y));
      }
  }
}

// kv_rec in bf16 8x8 blocks, each row-major: per lkp-row block the K tile's
// blocks [lkp/8][dh/8], then V's in column chunks dvt wide, each chunk's
// blocks [lkp/8][dvt/8]; rows past t are zero
void kv_rec_bf16(const uint16_t *k, const uint16_t *v, int ld, int c0, int t,
                 int dh, int lkp, int dvt, uint16_t *dst) {
  int nb = (t + lkp - 1) / lkp;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int b = 0; b < nb; b++) {
    uint16_t *kd = dst + (long)b * 2 * lkp * dh, *vd = kd + (long)lkp * dh;
    for (int i = 0; i < lkp; i++) {
      int r = b * lkp + i;
      for (int c = 0; c < dh; c += 8) {
        uint16_t *kp = kd + ((i / 8) * (dh / 8) + c / 8) * 64 + (i % 8) * 8;
        uint16_t *vp = vd + (long)(c / dvt) * lkp * dvt +
                       ((i / 8) * (dvt / 8) + c % dvt / 8) * 64 + (i % 8) * 8;
        if (r < t) {
          memcpy(kp, k + (long)r * ld + c0 + c, 16);
          memcpy(vp, v + (long)r * ld + c0 + c, 16);
        } else {
          memset(kp, 0, 16);
          memset(vp, 0, 16);
        }
      }
    }
  }
}

// q bf16 [nh][M][dh] in 8x8 blocks, per head [M/8][dh/8] each row-major
void q_tiles(const uint16_t *q, int nh, int M, int dh, uint16_t *dst) {
#pragma omp parallel for collapse(2) num_threads(row_threads()) schedule(static)
  for (int h = 0; h < nh; h++)
    for (int r = 0; r < M; r++) {
      const uint16_t *src = q + ((long)h * M + r) * dh;
      uint16_t *d = dst + ((long)h * M + (r & ~7)) * dh + (r & 7) * 8;
      for (int c = 0; c < dh; c += 8)
        memcpy(d + c * 8, src + c, 16);
    }
}

// q bf16 [nh][M][dh] -> bfp16, per head per tq-row tile the blocks [tq/8][dh/8]
void q_bfp(const uint16_t *q, int nh, int M, int dh, int tq, uint8_t *dst) {
  int nt = M / tq, nblk = (tq / 8) * (dh / 8);
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int ht = 0; ht < nh * nt; ht++) {
    const uint16_t *src = q + (long)ht * tq * dh;
    uint8_t *d = dst + 72L * nblk * ht;
    for (int mq = 0; mq < tq / 8; mq++)
      for (int x = 0; x < dh / 8; x++)
        bfp_block(src + mq * 8 * dh + x * 8, dh, 1,
                  d + 72 * (mq * (dh / 8) + x));
  }
}

// n groups of 8 bf16 -> n bfp16 groups
void bfp_rows(const uint16_t *src, long n, uint8_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (long i = 0; i < n; i++)
    bfp_group(src + 8 * i, 1, dst + 9 * i);
}

// rows [0, t), columns [k0, k1) of the GEMM's A from bf16 tiles
// [M/TM][K/TK][TM][TK] into bfp16, per tile the blocks [TM/16][TK/8][2]: row
// blocks in pairs, rows m, groups along k. k0 and k1 are multiples of 8. Tile
// (ty, s) goes to dst + (ty * dr + s * dk) tiles.
void tiles_bfp(const uint16_t *src, int t, int K, int TM, int TK, int k0,
               int k1, uint8_t *dst, long dr, long dk) {
  int ks = K / TK, nb = TM / 8, s0 = k0 / TK, ns = (k1 + TK - 1) / TK - s0;
  long tile = 72L * (TM / 8) * (TK / 8);
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int rs = 0; rs < (t + 7) / 8 * ns; rs++) {
    int rb = rs / ns, s = s0 + rs % ns;
    int ty = rb / nb, b = rb % nb;
    const uint16_t *blk = src + (((long)ty * ks + s) * TM + b * 8) * TK;
    uint8_t *d = dst + (ty * dr + s * dk) * tile + 72L * (b % 2);
    for (int kb = 0; kb < TK / 8; kb++) {
      int k = s * TK + kb * 8;
      if (k >= k0 && k < k1)
        bfp_block(blk + kb * 8, TK, 1, d + 144L * ((b / 2) * (TK / 8) + kb));
    }
  }
}

// rows[r] of x [*, ldx] f32, r < t, into the GEMM's A (tiles_bfp's layout),
// rounded to bf16 as tile_a does; rows past t in the last 8 are zeros
#ifdef __AVX512F__
// bfp_group of each 8 consecutive values of one row, n groups (n even): f32
// x, rounded to bf16 first; group j's 9 bytes at d + j * gs. Bit for bit
// bfp_group's result.
static inline void bfp_row_avx512(const float *x, int n, uint8_t *d, long gs) {
  const __m512i rb = _mm512_set1_epi32(0x7FFF), one = _mm512_set1_epi32(1);
  const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000u);
  for (int j = 0; j < n; j += 2) {
    __m512i u = _mm512_castps_si512(_mm512_loadu_ps(x + 8 * j));
    // round to nearest even bf16, kept as f32
    u = _mm512_add_epi32(
        u,
        _mm512_add_epi32(rb, _mm512_and_si512(_mm512_srli_epi32(u, 16), one)));
    u = _mm512_and_si512(u, hi);
    __m512 xv = _mm512_castsi512_ps(u);
    // the group's largest biased exponent, in every lane of the group
    __m512i e =
        _mm512_and_si512(_mm512_srli_epi32(u, 23), _mm512_set1_epi32(0xFF));
    __m512i m1 = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    m1 = _mm512_max_epu32(m1, _mm512_shuffle_epi32(m1, _MM_PERM_BADC));
    __m512i em = _mm512_max_epu32(
        m1, _mm512_shuffle_i32x4(m1, m1, _MM_SHUFFLE(2, 3, 0, 1)));
    // 2^(6 - (emax - 127)); groups with emax < 8 are written as zeros below
    __m512i emc = _mm512_max_epu32(em, _mm512_set1_epi32(8));
    __m512 sc = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), emc), 23));
    __m512 p = _mm512_mul_ps(xv, sc);
    __m512i m = _mm512_cvtps_epi32(p); // round to nearest even
    __m512i a = _mm512_abs_epi32(m);
    __m512i t1 = _mm512_max_epi32(a, _mm512_shuffle_epi32(a, _MM_PERM_CDAB));
    t1 = _mm512_max_epi32(t1, _mm512_shuffle_epi32(t1, _MM_PERM_BADC));
    __m512i top = _mm512_max_epi32(
        t1, _mm512_shuffle_i32x4(t1, t1, _MM_SHUFFLE(2, 3, 0, 1)));
    // emax < 8: zeros and values too small to keep
    __mmask16 small = _mm512_cmplt_epu32_mask(em, _mm512_set1_epi32(8));
    __mmask16 up = _mm512_cmpgt_epi32_mask(top, _mm512_set1_epi32(127));
    if (up) { // a mantissa rounded to 128: the group moves up an exponent
      m = _mm512_mask_cvtps_epi32(m, up,
                                  _mm512_mul_ps(p, _mm512_set1_ps(0.5f)));
      em = _mm512_mask_add_epi32(em, up, em, one);
    }
    m = _mm512_maskz_mov_epi32(~small, m);
    em = _mm512_maskz_mov_epi32(~small, em);
    __m128i q = _mm512_cvtepi32_epi8(m);
    uint8_t *d0 = d + j * gs, *d1 = d0 + gs;
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(em));
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(em, 2));
    _mm_storel_epi64((__m128i *)(d0 + 1), q);
    _mm_storel_epi64((__m128i *)(d1 + 1), _mm_unpackhi_epi64(q, q));
  }
}
#endif

// one item rs (8 rows by one K step) of tile_a_rows
static inline void tile_a_rows_rs(const float *x, int ldx, const int64_t *rows,
                                  int t, int K, int TM, int TK, uint8_t *dst,
                                  long dr, long dk, int rs) {
  int ks = K / TK, nb = TM / 8;
  long tile = 72L * (TM / 8) * (TK / 8);
  int rb = rs / ks, s = rs % ks, ty = rb / nb, b = rb % nb;
  uint8_t *d = dst + (ty * dr + s * dk) * tile + 72L * (b % 2);
#ifdef __AVX512F__
  static int scalar = -1; // HOSTOPS_SCALAR=1: the portable path (tests)
  if (scalar < 0)
    scalar = getenv("HOSTOPS_SCALAR") != NULL;
  if (!scalar) {
    uint8_t *db = d + 144L * ((b / 2) * (TK / 8));
    for (int g = 0; g < 8; g++) {
      int r = rb * 8 + g;
      if (r < t)
        bfp_row_avx512(x + rows[r] * (long)ldx + s * TK, TK / 8, db + 9 * g,
                       144);
      else
        for (int kb = 0; kb < TK / 8; kb++)
          memset(db + 9 * g + 144L * kb, 0, 9);
    }
    return;
  }
#endif
  for (int kb = 0; kb < TK / 8; kb++) {
    uint16_t blk[64];
    for (int g = 0; g < 8; g++) {
      int r = rb * 8 + g;
      const float *xs = x + (r < t ? rows[r] * (long)ldx : 0) + s * TK + kb * 8;
      for (int c = 0; c < 8; c++)
        blk[g * 8 + c] = r < t ? f2bf(xs[c]) : 0;
    }
    bfp_block(blk, 8, 1, d + 144L * ((b / 2) * (TK / 8) + kb));
  }
}

void tile_a_rows(const float *x, int ldx, const int64_t *rows, int t, int K,
                 int TM, int TK, uint8_t *dst, long dr, long dk) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int rs = 0; rs < (t + 7) / 8 * (K / TK); rs++)
    tile_a_rows_rs(x, ldx, rows, t, K, TM, TK, dst, dr, dk, rs);
}

// tile_a_rows for nj jobs in one parallel region: job j's t[j] rows
// rows + r0[j] into dst[j] (an address) with strides dr[j], dk[j]
void tile_a_rows_n(const float *x, int ldx, int K, int TM, int TK, int nj,
                   const int64_t *rows, const int64_t *r0, const int32_t *t,
                   const int64_t *dst, const int64_t *dr, const int64_t *dk) {
#pragma omp parallel num_threads(row_threads())
  for (int j = 0; j < nj; j++) {
#pragma omp for schedule(static) nowait
    for (int rs = 0; rs < (t[j] + 7) / 8 * (K / TK); rs++)
      tile_a_rows_rs(x, ldx, rows + r0[j], t[j], K, TM, TK,
                     (uint8_t *)(intptr_t)dst[j], dr[j], dk[j], rs);
  }
}

// An expert's GLU into the down GEMM's A (tiles_bfp's layout):
// bf16(u * SiLU(g)), c bf16 [t, ldc] holding u and g in turns of TK columns
// one item rs (8 rows by one K step) of glu_tile_a
static inline void glu_tile_a_rs(const uint16_t *c, int ldc, int t, int n,
                                 int TM, int TK, uint8_t *dst, long dr, long dk,
                                 int rs) {
  int ks = n / TK, nb = TM / 8;
  long tile = 72L * (TM / 8) * (TK / 8);
  int rb = rs / ks, s = rs % ks, ty = rb / nb, b = rb % nb;
  uint8_t *d = dst + (ty * dr + s * dk) * tile + 72L * (b % 2);
#ifdef __AVX512F__
  static int scalar = -1;
  if (scalar < 0)
    scalar = getenv("HOSTOPS_SCALAR") != NULL;
  if (!scalar && TK <= 256) {
    uint8_t *db = d + 144L * ((b / 2) * (TK / 8));
    float v[256];
    for (int g = 0; g < 8; g++) {
      int r = rb * 8 + g;
      if (r >= t) {
        for (int kb = 0; kb < TK / 8; kb++)
          memset(db + 9 * g + 144L * kb, 0, 9);
        continue;
      }
      const uint16_t *u = c + (long)r * ldc + 2 * s * TK;
      for (int i = 0; i < TK; i++) {
        float gv = bf2f(u[TK + i]);
        float sg = 1.f / (1.f + vexp(-gv));
        v[i] = bf2f(u[i]) * gv * sg;
      }
      bfp_row_avx512(v, TK / 8, db + 9 * g, 144);
    }
    return;
  }
#endif
  for (int kb = 0; kb < TK / 8; kb++) {
    uint16_t blk[64];
    for (int g = 0; g < 8; g++) {
      int r = rb * 8 + g;
      const uint16_t *u = c + (long)(r < t ? r : 0) * ldc + 2 * s * TK + kb * 8;
      for (int i = 0; i < 8; i++) {
        float gv = bf2f(u[TK + i]);
        float sg = 1.f / (1.f + vexp(-gv));
        blk[g * 8 + i] = r < t ? f2bf(bf2f(u[i]) * gv * sg) : 0;
      }
    }
    bfp_block(blk, 8, 1, d + 144L * ((b / 2) * (TK / 8) + kb));
  }
}

void glu_tile_a(const uint16_t *c, int ldc, int t, int n, int TM, int TK,
                uint8_t *dst, long dr, long dk) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int rs = 0; rs < (t + 7) / 8 * (n / TK); rs++)
    glu_tile_a_rs(c, ldc, t, n, TM, TK, dst, dr, dk, rs);
}

// glu_tile_a for nj jobs in one parallel region: job j's t[j] rows at c[j]
// (an address) into dst[j] with strides dr[j], dk[j]
void glu_tile_a_n(int ldc, int n, int TM, int TK, int nj, const int64_t *c,
                  const int32_t *t, const int64_t *dst, const int64_t *dr,
                  const int64_t *dk) {
#pragma omp parallel num_threads(row_threads())
  for (int j = 0; j < nj; j++) {
#pragma omp for schedule(static) nowait
    for (int rs = 0; rs < (t[j] + 7) / 8 * (n / TK); rs++)
      glu_tile_a_rs((const uint16_t *)(intptr_t)c[j], ldc, t[j], n, TM, TK,
                    (uint8_t *)(intptr_t)dst[j], dr[j], dk[j], rs);
  }
}

// Q4_K blocks as FastFlowLM's bundle stores them (32 output columns n by 256
// k, 4736 bytes: uint8 scales [8 groups][32 n], mins the same, nibbles
// [256 k][32 n] with the low nibble the even n, bf16 S [32], M [32]) -> the
// fused prefill's layout of the same block, 5120 bytes, which its dequant
// reads without rearranging. A k half of a block (one K step, a B packet),
// 2560 bytes:
//   nibbles [16-column half][group][8 k][8-column block] of [8 n][8 k]
//           tiles, the low nibble the even lane, 2048 bytes;
//   bf16 [group][16-column half][16] bf16(S s_j), then [16] bf16(M m_j),
//           rounded as the device rounds them, 512 bytes.
// The n blocks are row groups of four, laid out [block pair][k half][block of
// the pair][packet]: a GEMM panel reads a pair, whose K steps are then one
// run of bytes.
void q4k_prefill(const uint8_t *src, long n, uint8_t *dst) {
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (long b = 0; b < n; b++) {
    const uint8_t *s = src + b * 4736;
    // block b % 4 of its row group; + h * 2 * 2560 for its k half h
    uint8_t *d = dst + b / 4 * 4 * 5120 + b % 4 / 2 * 2 * 5120 + b % 2 * 2560;
    const uint8_t *q = s + 512;
    for (int h = 0; h < 2; h++)
      for (int p = 0; p < 2; p++)
        for (int g = 0; g < 4; g++)
          for (int kq = 0; kq < 4; kq++)
            for (int o = 0; o < 2; o++) {
              uint8_t *t = d + h * 5120 + (((p * 4 + g) * 4 + kq) * 2 + o) * 32;
              int k0 = h * 128 + g * 32 + kq * 8, n0 = p * 16 + o * 8;
              for (int j = 0; j < 32; j++) {
                int r = j / 4, c = (j % 4) * 2, nn = n0 + r;
                uint8_t lo = q[(k0 + c) * 16 + nn / 2] >> (4 * (nn & 1)) & 15;
                uint8_t hi =
                    q[(k0 + c + 1) * 16 + nn / 2] >> (4 * (nn & 1)) & 15;
                t[j] = lo | hi << 4;
              }
            }
    const uint16_t *S = (const uint16_t *)(s + 4608), *M = S + 32;
    for (int g = 0; g < 8; g++)
      for (int p = 0; p < 2; p++)
        for (int i = 0; i < 16; i++) {
          int nn = p * 16 + i;
          // the group's k half holds its constants
          uint16_t *cst =
              (uint16_t *)(d + (g / 4) * 5120 + 2048) + ((g % 4) * 2 + p) * 32;
          uint32_t su = (uint32_t)S[nn] << 16, mu = (uint32_t)M[nn] << 16;
          float sf, mf;
          memcpy(&sf, &su, 4);
          memcpy(&mf, &mu, 4);
          cst[i] = f2bf((float)s[g * 32 + nn] * sf);
          cst[16 + i] = f2bf((float)s[256 + g * 32 + nn] * mf);
        }
  }
}

// The row-split GEMM's output (device.py _gemm_rs), bf16 tiles [GNC][rounds]
// [mg][HR][16][64], -> rows: core rows ty0 .. ty0 + nty - 1 in turn (16 mg
// rows each, row 16 g + i of core row ty), the first t of them, columns < n,
// into dst [t][ldd].
void rs_untile(const uint16_t *c, int gnc, int rounds, int mg, int hr, int ty0,
               int nty, int t, int n, uint16_t *dst, int ldd) {
  const int rows = 16 * mg;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int o = 0; o < t; o++) {
    int ty = ty0 + o / rows, g = (o % rows) / 16, i = o % 16;
    if (ty >= ty0 + nty)
      continue;
    uint16_t *d = dst + (long)o * ldd;
    for (int p = 0; p < gnc * rounds && p * 64 < n; p++) {
      int r = p / gnc, tx = p % gnc;
      const uint16_t *s =
          c + ((((long)tx * rounds + r) * mg + g) * hr + ty) * 1024 + i * 64;
      int w = n - p * 64 < 64 ? n - p * 64 : 64;
      memcpy(d + p * 64, s, 2 * w);
    }
  }
}

// out[rows[r0[j] + i], :n] += w[r0[j] + i] y_j[i, :n] for the t[j] rows of
// each job j, y_j the row-split GEMM's tile-ordered output (rs_untile's c)
// at c + coff[j] with mg[j] groups: in one parallel region over the output
// rows, each adding its jobs' rows in job order (no races; the sums'
// order fixed). nout: out's rows.
void rs_scatter_n(float *out, int ldo, int nout, int n, const uint16_t *c,
                  int gnc, int rounds, int hr, int nj, const int64_t *coff,
                  const int32_t *mg, const int32_t *t, const int64_t *r0,
                  const int64_t *rows, const float *w) {
  long tot = r0[nj - 1] + t[nj - 1];
  int *cnt = calloc(nout + 1, sizeof(int)), *pos = malloc(tot * sizeof(int));
  int *job = malloc(tot * sizeof(int));
  for (int j = 0; j < nj; j++)
    for (int i = 0; i < t[j]; i++) {
      job[r0[j] + i] = j;
      cnt[rows[r0[j] + i] + 1]++;
    }
  for (int r = 0; r < nout; r++)
    cnt[r + 1] += cnt[r];
  int *fill = malloc(nout * sizeof(int));
  memcpy(fill, cnt, nout * sizeof(int));
  for (long q = 0; q < tot; q++) // ascending q: each row's jobs in order
    pos[fill[rows[q]]++] = (int)q;
#pragma omp parallel for num_threads(row_threads()) schedule(dynamic, 8)
  for (int r = 0; r < nout; r++) {
    float *o = out + (long)r * ldo;
    for (int e = cnt[r]; e < cnt[r + 1]; e++) {
      const long q = pos[e];
      const int j = job[q], i = (int)(q - r0[j]), m = mg[j];
      const int ty = i / (16 * m), g = (i % (16 * m)) / 16, ii = i % 16;
      const float wi = w[q];
      for (int p = 0; p < gnc * rounds && p * 64 < n; p++) {
        const int rr = p / gnc, tx = p % gnc;
        const uint16_t *src =
            c + coff[j] +
            ((((long)tx * rounds + rr) * m + g) * hr + ty) * 1024 + ii * 64;
        const int wd = n - p * 64 < 64 ? n - p * 64 : 64;
        int k = 0;
#ifdef __AVX512F__
        const __m512 wv = _mm512_set1_ps(wi);
        for (; k + 16 <= wd; k += 16) {
          __m512 y = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    (const __m256i *)(src + k))),
                                16));
          float *ok = o + p * 64 + k;
          _mm512_storeu_ps(
              ok, _mm512_add_ps(_mm512_loadu_ps(ok), _mm512_mul_ps(wv, y)));
        }
#endif
        for (; k < wd; k++)
          o[p * 64 + k] += wi * bf2f(src[k]);
      }
    }
  }
  free(cnt);
  free(pos);
  free(job);
  free(fill);
}

// The jobs of one group of a batched row-split sequence (txn_batch.build):
// job i's tasks (tasks + (i % 2) L, BD set i % 2) with off[3 i + a] added to
// the 64-bit arg_plus at each word plus[k] of argument parg[k], and after
// the tasks of job i > 0 the waits for job i - 1's C; the last job's waits
// at the end. nj (L + Lw) words into dst.
void txn_jobs(uint32_t *dst, const uint32_t *tasks, int L,
              const uint32_t *waits, int Lw, const int64_t *plus,
              const int32_t *parg, int np, const int64_t *off, int nj) {
  for (int i = 0; i < nj; i++) {
    uint32_t *d = dst + (long)i * (L + Lw) - (i ? Lw : 0);
    if (i) {
      memcpy(d, tasks + (i % 2) * (long)L, 4L * L);
      memcpy(d + L, waits, 4L * Lw);
    } else {
      memcpy(d, tasks, 4L * L);
    }
    for (int k = 0; k < np; k++) {
      uint32_t *w = d + plus[k];
      uint64_t v =
          ((uint64_t)w[1] << 32 | w[0]) + (uint64_t)off[3 * i + parg[k]];
      w[0] = (uint32_t)v;
      w[1] = (uint32_t)(v >> 32);
    }
  }
  memcpy(dst + (long)nj * (L + Lw) - Lw, waits, 4L * Lw);
}

// rs_untile into float32 rows
void rs_untile_f32(const uint16_t *c, int gnc, int rounds, int mg, int hr,
                   int ty0, int nty, int t, int n, float *dst, int ldd) {
  const int rows = 16 * mg;
#pragma omp parallel for num_threads(row_threads()) schedule(static)
  for (int o = 0; o < t; o++) {
    int ty = ty0 + o / rows, g = (o % rows) / 16, i = o % 16;
    if (ty >= ty0 + nty)
      continue;
    float *d = dst + (long)o * ldd;
    for (int p = 0; p < gnc * rounds && p * 64 < n; p++) {
      int r = p / gnc, tx = p % gnc;
      const uint16_t *s =
          c + ((((long)tx * rounds + r) * mg + g) * hr + ty) * 1024 + i * 64;
      int w = n - p * 64 < 64 ? n - p * 64 : 64;
      for (int j = 0; j < w; j++) {
        uint32_t u = (uint32_t)s[j] << 16;
        memcpy(d + p * 64 + j, &u, 4);
      }
    }
  }
}
