// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host side of a prefill on the run-time shape bfp16 GEMM
// (matrix_multiplication/bfp16_runtime_shape; tm 64, tn 112, tk 64):
// A [M/64][K/64][m2 4][k1 8][m1 2][m0 8][k0 8] and
// B [N/tn][K/64][n2][k1 8][n1 2][n0 8][k0 8], each 8 x 8 block as 8 bfp16
// groups of 8 k, 9 bytes each. The weights are Q4_K blocks, dequantized here
// as the cores' dq4k_bfp16 dequantizes them. A model's host file includes this
// one and adds its own steps (rt_prefill.py's hooks).
#include "hostops.c"

// the packers' threads: memory-bound, all the host's cores (hostops' ops use
// row_threads(), at most NT)
#define PACK_THREADS 16
#define GA_TILE 4608L // 64 x 64 bfp16

// f32 -> one bfp16 group, as the AIE2P converts an f32 accumulator: the block
// exponent from the largest |x|, each mantissa rounded to nearest even, the
// exponent up by one only if a mantissa leaves [-128, 127].
static inline void bfp_group_f32(const float *x, uint8_t *dst) {
  int emax = 0;
  for (int i = 0; i < 8; i++) {
    uint32_t u;
    memcpy(&u, x + i, 4);
    int e = (u >> 23) & 0xFF;
    emax = e > emax ? e : emax;
  }
  for (int pass = 0; pass < 3; pass++) {
    // in double: 2^(133 - emax) is past float's range for small groups
    double sc = ldexp(1.0, 133 - emax);
    double m[8];
    int out = 0;
    for (int i = 0; i < 8; i++) {
      m[i] = rint((double)x[i] * sc);
      out |= m[i] > 127.f || m[i] < -128.f;
    }
    if (!out || pass == 2) {
      dst[0] = (uint8_t)emax;
      for (int i = 0; i < 8; i++)
        dst[1 + i] = (uint8_t)(int8_t)m[i];
      return;
    }
    emax++;
  }
}

static inline float bf_f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Q4_K blocks [nrb][ncb][4736] (32 output columns by 256 k each, the bundle's
// layout) -> the B of a GEMM piece: K [k0, k0 + kp), N [n0, n0 + npc) (k0, kp
// multiples of 256, npc of tn), B tiles tn wide, zero past the weight's K and
// N. Per element
//   w = fma(128 + q, S s_j, M m_j - 128 S s_j)
// in f32 with S s_j, M m_j rounded to bf16, as dq4k_bfp16 computes it, then
// rounded to bfp16 by bfp_group_f32.
void q4k_pack_b(const uint8_t *blocks, int nrb, int ncb, int k0, int kp, int n0,
                int npc, int tn, uint8_t *dst) {
  const int kt = kp / 64;
  const long gb = (long)tn * 64 * 9 / 8; // one tn x 64 B tile
  memset(dst, 0, (size_t)npc / tn * kt * gb);
  const int rb0 = n0 / 32, rb1 = (n0 + npc + 31) / 32;
  const int cb0 = k0 / 256;
  const int cb1 = (k0 + kp) / 256 < ncb ? (k0 + kp) / 256 : ncb;
#pragma omp parallel for collapse(2) num_threads(PACK_THREADS) schedule(static)
  for (int rb = rb0; rb < rb1; rb++)
    for (int cb = cb0; cb < cb1; cb++) {
      if (rb >= nrb)
        continue;
      const uint8_t *s = blocks + ((long)rb * ncb + cb) * 4736;
      const uint8_t *q = s + 512;
      const uint16_t *S = (const uint16_t *)(s + 4608), *Mn = S + 32;
      for (int nn = 0; nn < 32; nn++) {
        int n = rb * 32 + nn - n0;
        if (n < 0 || n >= npc)
          continue;
        float sf = bf_f(S[nn]), mf = bf_f(Mn[nn]);
        for (int g = 0; g < 8; g++) { // 32 k per group
          float ss = bf_f(f2bf((float)s[g * 32 + nn] * sf));
          float mm = bf_f(f2bf((float)s[256 + g * 32 + nn] * mf));
          float c0 = mm - 128.f * ss;
          for (int k8 = 0; k8 < 4; k8++) {
            float w[8];
            int kk = g * 32 + k8 * 8;
            for (int i = 0; i < 8; i++) {
              int v = q[(kk + i) * 16 + nn / 2] >> (4 * (nn & 1)) & 15;
              w[i] = fmaf(128.f + (float)v, ss, c0);
            }
            int k = cb * 256 + kk - k0; // within the piece
            long off =
                ((long)(n / tn) * kt + k / 64) * gb +
                ((((n % tn) / 16 * 8 + (k % 64) / 8) * 2 + (n % 16) / 8) * 8 +
                 n % 8) *
                    9;
            bfp_group_f32(w, dst + off);
          }
        }
      }
    }
}

static void glu_run(const float *restrict u, const float *restrict g, int w,
                    float *restrict y) {
  for (int j = 0; j < w; j++)
    y[j] = u[j] * (g[j] / (1.f + vexp(-g[j])));
}

// ---- a run-time shape GEMM's outputs: n K pieces' C buffers (bf16, the
// f32 sum of the piece's K steps rounded), each [N / 112][mp][112] (column
// panels of 112, mp rows each), summed in f32 in piece order after acc (the
// f32 sum of the pieces before them, psum_fold's; or null): row r ----

#define PAN 112

// columns [c0, c0 + w) (c0 a multiple of PAN) of row r into out
static void psum_cols(const float *acc, const uint16_t *const *srcs, int n,
                      long mp, int r, int c0, int w, float *restrict out) {
  for (int c = 0; c < w; c += PAN) {
    const long off = ((long)((c0 + c) / PAN) * mp + r) * PAN;
    const int wd = w - c < PAN ? w - c : PAN;
    float *restrict o = out + c;
    int i = 0;
    if (acc)
      for (int j = 0; j < wd; j++)
        o[j] = acc[off + j];
    else
      for (int j = 0, k = i++; j < wd; j++)
        o[j] = bf_f(srcs[k][off + j]);
    for (; i < n; i++) {
      const uint16_t *restrict s = srcs[i] + off;
      for (int j = 0; j < wd; j++)
        o[j] += bf_f(s[j]);
    }
  }
}

static void psum_run(const float *acc, const uint16_t *const *srcs, int n,
                     long mp, int r, int w, float *restrict out) {
  psum_cols(acc, srcs, n, mp, r, 0, w, out);
}

// acc (= with init, else +=) the sum of the n buffers srcs, rows [0, t) of
// each of npan panels (psum_run's layout, mp rows a panel), in order: K
// pieces folded while the device runs the next
void psum_fold(float *acc, const uint16_t *const *srcs, int n, long mp, int t,
               int npan, int init) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int p = 0; p < npan; p++) {
    const long off = (long)p * mp * PAN, len = (long)t * PAN;
    float *restrict a = acc + off;
    for (int i = 0; i < n; i++) {
      const uint16_t *restrict s = srcs[i] + off;
      if (init && i == 0)
        for (long j = 0; j < len; j++)
          a[j] = bf_f(s[j]);
      else
        for (long j = 0; j < len; j++)
          a[j] += bf_f(s[j]);
    }
  }
}

// ---- the norms fused with their neighbours ----

// Row r of the A of K pieces kp wide (npieces of them, dsts[i] the i-th,
// [Mp / 64] row tiles, the GEMM's A layout) from y (kx columns, or
// null: a row past the prompt); columns past kx zero.
static void pack_row(const float *y, int kx, int r, int kp, int npieces,
                     uint8_t *const *dsts) {
  const int kt = kp / 64;
  long base = (long)(r / 64) * kt * GA_TILE +
              (((r % 64) / 16 * 8) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
  for (int i = 0; i < npieces; i++)
    for (int s = 0; s < kt; s++) {
      int k0 = i * kp + s * 64;
      uint8_t *d = dsts[i] + base + s * GA_TILE;
      if (!y || k0 >= kx) {
        for (int kb = 0; kb < 8; kb++)
          memset(d + 144L * kb, 0, 9);
        continue;
      }
#ifdef __AVX512F__
      bfp_row_avx512(y + k0, 8, d, 144);
#else
      for (int kb = 0; kb < 8; kb++) {
        uint16_t b[8];
        for (int q = 0; q < 8; q++)
          b[q] = f2bf(y[k0 + kb * 8 + q]);
        bfp_group(b, 1, d + 144L * kb);
      }
#endif
    }
}

// y = rms(a) * w over kx columns (hostops' rms, its order of operations)
static void rms_row(const float *a, int kx, const float *w, float eps,
                    float *restrict y) {
  float inv = 1.f / sqrtf(sumsq(a, kx) / kx + eps);
  for (int j = 0; j < kx; j++)
    y[j] = a[j] * inv * w[j];
}

// The A (pack_row's) of rms(x) * w over each row's kx columns; rows past t
// zero.
void rms_pack_a(const float *x, long ldx, int kx, int t, int Mp, const float *w,
                float eps, int kp, int npieces, uint8_t *const *dsts) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < Mp; r++) {
    float y[kx];
    if (r < t)
      rms_row(x + r * ldx, kx, w, eps, y);
    pack_row(r < t ? y : NULL, kx, r, kp, npieces, dsts);
  }
}

// x[r] += rms(y[r]) * w (w null: x[r] += y[r]), y the GEMM's output: acc and
// its nk K pieces' C buffers summed (psum_run's, mp rows a panel). With wn,
// also the next GEMM's A (pack_row's, rows [0, Mp), past t zero) of rms(x[r]) *
// wn (eps en), as rms_pack_a packs it, while the row is in cache (FastFlowLM's
// add_norm_pack_groups).
void post_add(const float *acc, const uint16_t *const *srcs, int nk, long mp,
              int t, int d, const float *w, float eps, float *x, long ldx,
              const float *wn, float en, int Mp, int kp, int npieces,
              uint8_t *const *dsts) {
  // blocks of PA_RB rows: their sums read panel by panel (runs of PA_RB
  // rows, contiguous), then each row's norms
  enum { PA_RB = 8 };
  const int nr = wn ? Mp : t;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int b0 = 0; b0 < nr; b0 += PA_RB) {
    const int b1 = b0 + PA_RB < nr ? b0 + PA_RB : nr;
    const int s1 = b1 < t ? b1 : t; // rows of the prompt in the block
    float(*yb)[d] = malloc(sizeof(float) * PA_RB * d);
    for (int c = 0; c < d; c += PAN)
      for (int r = b0; r < s1; r++)
        psum_cols(acc, srcs, nk, mp, r, c, d - c < PAN ? d - c : PAN,
                  yb[r - b0] + c);
    for (int r = b0; r < b1; r++) {
      float *y = yb[r - b0];
      if (r >= t) {
        pack_row(NULL, d, r, kp, npieces, dsts);
        continue;
      }
      float *xr = x + r * ldx;
      if (w) {
        float inv = 1.f / sqrtf(sumsq(y, d) / d + eps);
        for (int j = 0; j < d; j++)
          xr[j] += y[j] * inv * w[j];
      } else {
        for (int j = 0; j < d; j++)
          xr[j] += y[j];
      }
      if (wn) {
        rms_row(xr, d, wn, en, y);
        pack_row(y, d, r, kp, npieces, dsts);
      }
    }
    free(yb);
  }
}

// A gated MLP's up | gate GEMM, units [u0, u1) of its columns (each `unit`
// gate columns, then the same up columns: 2 unit columns of its C, n K
// pieces' C buffers in psum_run's layout), as SiLU(gate) * up, rounded to bf16
// and bfp16 as pack_row rounds them, into the down GEMM's A dst (kt K tiles a
// row tile; columns u * unit.. of the intermediate, those below ic). Rows
// [0, t).
void glu_pack(const uint16_t *const *srcs, int n, long mp, int t, int unit,
              int u0, int u1, int ic, int kt, uint8_t *dst) {
  // a task: 64 rows (one row tile) x the fewest units that fill whole K
  // tiles, whose C reads are runs of 64 rows of a panel, contiguous
  int pu = 1;
  while (pu * unit % 64)
    pu++;
  const int nrb = (t + 63) / 64, ntask = (u1 - u0 + pu - 1) / pu;
#pragma omp parallel for collapse(2) num_threads(PACK_THREADS) schedule(static)
  for (int rb = 0; rb < nrb; rb++)
    for (int tk = 0; tk < ntask; tk++) {
      const int q0 = u0 + pu * tk, q1 = q0 + pu < u1 ? q0 + pu : u1;
      const int c0 = q0 * unit;
      const int c1 = q1 * unit < ic ? q1 * unit : ic;
      float g[unit], u[unit], y[pu * unit];
      for (int r = rb * 64; r < t && r < rb * 64 + 64; r++) {
        for (int q = q0; q < q1; q++) {
          psum_cols(NULL, srcs, n, mp, r, 2 * q * unit, unit, g);
          psum_cols(NULL, srcs, n, mp, r, (2 * q + 1) * unit, unit, u);
          glu_run(u, g, unit, y + (q - q0) * unit);
        }
        long base = (long)rb * kt * GA_TILE +
                    (((r % 64) / 16 * 8) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
        for (int col = c0; col < c1; col += 64) {
          uint8_t *d = dst + base + (long)(col / 64) * GA_TILE;
          const float *yb = y + (col - c0);
#ifdef __AVX512F__
          bfp_row_avx512(yb, 8, d, 144);
#else
          for (int kb = 0; kb < 8; kb++) {
            uint16_t bb[8];
            for (int k = 0; k < 8; k++)
              bb[k] = f2bf(yb[kb * 8 + k]);
            bfp_group(bb, 1, d + 144L * kb);
          }
#endif
        }
      }
    }
}
