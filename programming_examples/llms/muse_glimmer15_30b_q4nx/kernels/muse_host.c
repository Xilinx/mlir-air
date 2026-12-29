// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host side of Muse Glimmer's prefill on the f32-accumulating bfp16 GEMM
// (tm 64, tn 112 or 64, tk 64; A [M/64][K/64][m2 4][k1 8][m1 2][m0 8][k0 8]
// and B [N/tn][K/64][n2][k1 8][n1 2][n0 8][k0 8], each 8 x 8 block as 8 bfp16
// groups of 8 k, 9 bytes each). The weights are the bundle's Q4_K blocks,
// dequantized here exactly as the cores' dq4k_bfp16 would dequantize them.
#include "../../shared/fused_prefill/kernels/hostops.c"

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

// rows [0, t) of x (f32, row stride ldx, kx columns), columns [k0, k0 + kp),
// rounded to bf16 and then bfp16 as the GEMM's A ([Mp / 64] row tiles; rows
// past t and columns past kx zero)
void pack_a_f32(const float *x, long ldx, int kx, int t, int Mp, int k0, int kp,
                uint8_t *dst) {
  const int kt = kp / 64;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < Mp; r++) {
    long base = (long)(r / 64) * kt * GA_TILE +
                (((r % 64) / 16 * 8) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
    for (int s = 0; s < kt; s++) {
      uint8_t *d = dst + base + s * GA_TILE;
      if (r >= t || k0 + s * 64 >= kx) {
        for (int kb = 0; kb < 8; kb++)
          memset(d + 144L * kb, 0, 9);
        continue;
      }
      const float *xs = x + r * ldx + k0 + s * 64;
#ifdef __AVX512F__
      bfp_row_avx512(xs, 8, d, 144);
#else
      for (int kb = 0; kb < 8; kb++) {
        uint16_t b[8];
        for (int i = 0; i < 8; i++)
          b[i] = f2bf(xs[kb * 8 + i]);
        bfp_group(b, 1, d + 144L * kb);
      }
#endif
    }
  }
}

// as pack_a_f32 from bf16 (kx a multiple of 64 for pack_a_f32, of 8 here):
// element (r, k) at src[r * rs + (k / 128) * ks +
// k % 128] (rows: rs = ld, ks = 128; bf16 tiles [K / 128][TM][128] of a
// chunk: rs = 128, ks = TM * 128)
void pack_a_bf16(const uint16_t *src, long rs, long ks, int kx, int t, int Mp,
                 int k0, int kp, uint8_t *dst) {
  const int kt = kp / 64;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < Mp; r++) {
    long base = (long)(r / 64) * kt * GA_TILE +
                (((r % 64) / 16 * 8) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
    for (int s = 0; s < kt; s++)
      for (int kb = 0; kb < 8; kb++) {
        uint8_t *d = dst + base + s * GA_TILE + 144L * kb;
        if (r >= t || k0 + s * 64 + kb * 8 >= kx) {
          memset(d, 0, 9);
          continue;
        }
        int k = k0 + s * 64 + kb * 8;
        bfp_group(src + r * rs + (k / 128) * ks + k % 128, 1, d);
      }
  }
}

// ---- a GEMM's outputs: the K pieces of an N piece, n C buffers (bf16 rows,
// stride ldc), summed in f32 in piece order, rows [0, t), columns [0, w) ----

static void csum_run(const uint16_t *const *srcs, int n, long off, int w,
                     float *restrict out) {
  const uint16_t *restrict s0 = srcs[0] + off;
  for (int j = 0; j < w; j++)
    out[j] = bf_f(s0[j]);
  for (int i = 1; i < n; i++) {
    const uint16_t *restrict s = srcs[i] + off;
    for (int j = 0; j < w; j++)
      out[j] += bf_f(s[j]);
  }
}

// dst (f32, row stride ldd) = the sum
void sum_c_f32(const uint16_t *const *srcs, int n, long ldc, int t, int w,
               float *dst, long ldd) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++)
    csum_run(srcs, n, (long)r * ldc, w, dst + (long)r * ldd);
}

// dst (bf16, row stride ldd) = the sum, rounded to nearest even
void sum_c_bf16(const uint16_t *const *srcs, int n, long ldc, int t, int w,
                uint16_t *dst, long ldd) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++) {
    float acc[w];
    csum_run(srcs, n, (long)r * ldc, w, acc);
    uint16_t *restrict d = dst + (long)r * ldd;
    for (int j = 0; j < w; j++)
      d[j] = f2bf(acc[j]);
  }
}

static void glu_run(const float *restrict u, const float *restrict g, int w,
                    float *restrict y) {
  for (int j = 0; j < w; j++)
    y[j] = u[j] * (g[j] / (1.f + vexp(-g[j])));
}

// y (f32, row stride ldy) = u silu(g), u and g each the sum of its pieces
void glu_c(const uint16_t *const *u, int nu, const uint16_t *const *g, int ng,
           long ldc, int t, int w, float *y, long ldy) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++) {
    float su[w], sg[w];
    csum_run(u, nu, (long)r * ldc, w, su);
    csum_run(g, ng, (long)r * ldc, w, sg);
    glu_run(su, sg, w, y + (long)r * ldy);
  }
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
// [Mp / 64] row tiles as pack_a_f32 writes them) from y (kx columns, or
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

// x[r] += rms(y[r]) * w, y the GEMM's output: acc and its nk K pieces' C
// buffers summed (psum_run's, mp rows a panel). With wn, also the next GEMM's A
// (pack_row's, rows [0, Mp), past t zero) of rms(x[r]) * wn (eps en), as
// rms_pack_a packs it, while the row is in cache (FastFlowLM's
// add_norm_pack_groups).
void post_add(const float *acc, const uint16_t *const *srcs, int nk, long mp, int t, int d,
              const float *w, float eps, float *x, long ldx,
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
    float (*yb)[d] = malloc(sizeof(float) * PA_RB * d);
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
      float inv = 1.f / sqrtf(sumsq(y, d) / d + eps);
      float *xr = x + r * ldx;
      for (int j = 0; j < d; j++)
        xr[j] += y[j] * inv * w[j];
      if (wn) {
        rms_row(xr, d, wn, en, y);
        pack_row(y, d, r, kp, npieces, dsts);
      }
    }
    free(yb);
  }
}

// flash_attn_bfp16's packed operands of one 64 x 64 bfp16 operand: the byte
// offset of row r's group of columns k1 * 8.. + 8, with the tiles (i, k1, j)
// in that order (kn column groups) and rows rowmap(i, j) * 8.. + 8.
static inline long fa_off(int r, int k1, int kn, int q) {
  int rb = r / 8, i, j;
  if (q) { // Q (A of S = Q K^T): rows (m1 * 4 + mi) * 8, tile (mi, k1, m1)
    j = rb / 4;
    i = rb % 4;
  } else { // K, V^T (B): rows ri * 16 + r1 * 8, tile (ri, k1, r1)
    i = rb / 2;
    j = rb % 2;
  }
  return ((long)(i * kn + k1) * 2 + j) * 72 + (r % 8) * 9;
}

// qkv_post for flash_attn_bfp16: the chunk's rows (rows r0 + r of the nk C
// buffers, psum_run's, rows R + r of the prompt, [0, t); the rest of the chunk's 64-row
// blocks zero) summed into qg, then q (rms with qn, rotary, * qscale) packed
// as its qp [nq][nb][9216 B], k (rms with kn, rotary) and v to k_out / v_out
// (bf16 [t, nkv dh]) and both into its kvp [nkv][nb][K | V^T][9216 B]
// (dh 128: K one operand of 16 column groups, V^T two of 8 key groups).
void qkv_post_fa(const float *acc, const uint16_t *const *srcs, int nk, long mp, int r0, int R, int t, int w, int nq, int nkv, int kc,
                 const float *qn, const float *kn, float eps, const float *cs,
                 const float *sn, int hr, float qscale, int nb, uint8_t *qp,
                 uint8_t *kvp, uint16_t *qg, long ldq, uint16_t *k_out,
                 uint16_t *v_out) {
  const int dh = 128, nr = (t + 63) / 64 * 64;
  const long OP = 9216; // one packed 64 x 128 operand
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < nr; r++) {
    const int row = R + r, b = row / 64, rr = row % 64;
    uint16_t qr[nq * dh], kr[nkv * dh];
    if (r < t) {
      float y[w];
      uint16_t *g = qg + (long)r * ldq;
      psum_run(acc, srcs, nk, mp, r0 + r, w, y);
      for (int j = 0; j < w; j++)
        g[j] = f2bf(y[j]);
      const float *c = cs ? cs + (long)r * hr : 0,
                  *sv = cs ? sn + (long)r * hr : 0;
      int h2 = cs ? hr : 0;
      head_row(g, nq, dh, 0, qn, eps, c, sv, h2, qscale, qr, dh);
      head_row(g + kc, nkv, dh, 0, kn, eps, c, sv, h2, 1.f, kr, dh);
      memcpy(k_out + (long)r * nkv * dh, kr, sizeof kr);
      head_row(g + kc + nkv * dh, nkv, dh, 0, 0, eps, 0, 0, 0, 1.f,
               v_out + (long)r * nkv * dh, dh);
    } else {
      memset(qr, 0, sizeof qr);
      memset(kr, 0, sizeof kr);
    }
#ifdef __AVX512F__
    // a row's 16 groups of a head are 144 bytes apart (fa_off): one row of
    // bfp_row_avx512 each, as bf16 values in f32
    float qf[nq * dh], kf[nkv * dh];
    for (int i = 0; i < nq * dh; i++)
      qf[i] = bf_f(qr[i]);
    for (int i = 0; i < nkv * dh; i++)
      kf[i] = bf_f(kr[i]);
    for (int h = 0; h < nq; h++)
      bfp_row_avx512(qf + h * dh, 16,
                     qp + (h * (long)nb + b) * OP + fa_off(rr, 0, 16, 1), 144);
    for (int h = 0; h < nkv; h++)
      bfp_row_avx512(kf + h * dh, 16,
                     kvp + (h * (long)nb + b) * 2 * OP + fa_off(rr, 0, 16, 0),
                     144);
#else
    for (int h = 0; h < nq; h++)
      for (int k1 = 0; k1 < 16; k1++)
        bfp_group(qr + h * dh + 8 * k1, 1,
                  qp + (h * (long)nb + b) * OP + fa_off(rr, k1, 16, 1));
    for (int h = 0; h < nkv; h++)
      for (int k1 = 0; k1 < 16; k1++)
        bfp_group(kr + h * dh + 8 * k1, 1,
                  kvp + (h * (long)nb + b) * 2 * OP + fa_off(rr, k1, 16, 0));
#endif
  }
  // V^T: a group is 8 keys of one column, so 8 rows at a time
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r8 = 0; r8 < nr; r8 += 8) {
    const int row = R + r8, b = row / 64, k1 = row % 64 / 8;
    for (int h = 0; h < nkv; h++) {
      uint8_t *vd = kvp + ((h * (long)nb + b) * 2 + 1) * OP;
#ifdef __AVX512F__
      // 8 columns' groups (8 keys each) are one 72-byte tile: the 8 rows
      // transposed, then bfp_row_avx512 over the 8 groups, 9 bytes apart
      for (int d0 = 0; d0 < dh; d0 += 8) {
        float blk[64];
        for (int c = 0; c < 8; c++)
          for (int i = 0; i < 8; i++)
            blk[c * 8 + i] =
                r8 + i < t
                    ? bf_f(v_out[(long)(r8 + i) * nkv * dh + h * dh + d0 + c])
                    : 0.f;
        bfp_row_avx512(blk, 8, vd + d0 / 64 * 4608 + fa_off(d0 % 64, k1, 8, 0),
                       9);
      }
#else
      for (int d = 0; d < dh; d++) {
        uint16_t col[8];
        for (int i = 0; i < 8; i++)
          col[i] =
              r8 + i < t ? v_out[(long)(r8 + i) * nkv * dh + h * dh + d] : 0;
        bfp_group(col, 1, vd + d / 64 * 4608 + fa_off(d % 64, k1, 8, 0));
      }
#endif
    }
  }
}

// The output gate on flash_attn_bfp16's output pa ([nb][nq][2 halves][4608
// B], the O GEMM's packed A; its rows mapped as Q's if qmap, else as K's):
// rows R + r, r in [0, t), each gated as o_gate_pack gates (bf16(o
// bf16(sigmoid(gate)))) and packed into the o GEMM's A (pack_row's, row
// rd + r of K pieces kp wide); gate bf16 [t, ldg].
#ifdef __AVX512F__
// hostops' vexp on 16 lanes, the same operations in the same order (no FMA)
static inline __m512 vexp16(__m512 x) {
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)),
                    _mm512_set1_ps(88.f));
  __m512 n =
      _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_sub_ps(x, _mm512_mul_ps(n, _mm512_set1_ps(0.693145752f)));
  r = _mm512_sub_ps(r, _mm512_mul_ps(n, _mm512_set1_ps(1.42860677e-6f)));
  const float c[] = {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f};
  __m512 p = _mm512_set1_ps(1.f / 720);
  for (int i = 0; i < 6; i++)
    p = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(c[i]));
  __m512i e = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(e));
}

// f2bf then bf_f on 16 lanes: v rounded to bf16 (nearest even)
static inline __m512 bf_round16(__m512 v) {
  __m512i u = _mm512_castps_si512(v);
  __m512i odd =
      _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  u = _mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7FFF)));
  return _mm512_castsi512_ps(
      _mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u)));
}
#endif

void fa_o_gate_pack(const uint8_t *pa, int nb, int nq, int qmap, int R, int t,
                    const uint16_t *gate, int ldg, int rd, int kp, int npieces,
                    uint8_t *const *dsts) {
  const int dh = 128, n = nq * dh;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++) {
    const int row = R + r, b = row / 64, rr = row % 64;
    const uint16_t *g = gate + (long)r * ldg;
    long off[8]; // the row's group of each 8 columns of a half
    for (int k1 = 0; k1 < 8; k1++)
      off[k1] = fa_off(rr, k1, 8, qmap);
    float y[n];
    for (int h = 0; h < nq; h++)
      for (int hh = 0; hh < 2; hh++) {
        const uint8_t *op = pa + (((long)b * nq + h) * 2 + hh) * 4608;
        float *yc = y + h * dh + hh * 64;
        const uint16_t *gc = g + (yc - y);
        // 2^(e - 133), a group's scale, from its bits (e > 6; below, every
        // value of the group is far under bf16's normal range)
        float sc[8];
        for (int k1 = 0; k1 < 8; k1++) {
          uint32_t e = op[off[k1]];
          uint32_t sb = e > 6 ? (e - 6) << 23 : 0;
          memcpy(sc + k1, &sb, 4);
        }
#ifdef __AVX512F__
        for (int k1 = 0; k1 < 8; k1 += 2) {
          // two groups' mantissas, 16 values of the row
          __m128i m = _mm_unpacklo_epi64(
              _mm_loadl_epi64((const __m128i *)(op + off[k1] + 1)),
              _mm_loadl_epi64((const __m128i *)(op + off[k1 + 1] + 1)));
          __m512 s = _mm512_insertf32x8(_mm512_set1_ps(sc[k1]),
                                        _mm256_set1_ps(sc[k1 + 1]), 1);
          __m512 o =
              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(m)), s);
          __m512 gv = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    (const __m256i *)(gc + k1 * 8))),
                                16));
          __m512 one = _mm512_set1_ps(1.f);
          __m512 sg = bf_round16(_mm512_div_ps(
              one, _mm512_add_ps(
                       one, vexp16(_mm512_sub_ps(_mm512_setzero_ps(), gv)))));
          _mm512_storeu_ps(yc + k1 * 8, bf_round16(_mm512_mul_ps(o, sg)));
        }
#else
        for (int k1 = 0; k1 < 8; k1++) {
          const uint8_t *gp = op + off[k1];
          for (int i = 0; i < 8; i++) {
            float o = (float)(int8_t)gp[1 + i] * sc[k1];
            float sg = bf_f(f2bf(1.f / (1.f + vexp(-bf_f(gc[k1 * 8 + i])))));
            yc[k1 * 8 + i] = bf_f(f2bf(o * sg));
          }
        }
#endif
      }
    pack_row(y, n, rd + r, kp, npieces, dsts);
  }
}

// The up | gate GEMM's units [u0, u1) (each GU_UNIT gate columns, then the
// same up columns: 2 GU_UNIT columns of its C, n K pieces' C buffers in
// psum_run's layout) as SiLU(gate) * up, rounded to bf16 and bfp16 as
// pack_row rounds them, into the down GEMM's A dst (kt K tiles a row tile;
// columns u * GU_UNIT.. of the intermediate, those below ic). Rows [0, t).
#define GU_UNIT 224
void glu_pack(const uint16_t *const *srcs, int n, long mp, int t, int u0, int u1,
              int ic, int kt, uint8_t *dst) {
  // a task: 64 rows (one row tile) x 2 units (7 K tiles), whose C reads are
  // runs of 64 rows of a panel, contiguous
  const int nrb = (t + 63) / 64, npair = (u1 - u0 + 1) / 2;
#pragma omp parallel for collapse(2) num_threads(PACK_THREADS) schedule(static)
  for (int rb = 0; rb < nrb; rb++)
    for (int pr = 0; pr < npair; pr++) {
      const int q0 = u0 + 2 * pr, q1 = q0 + 2 < u1 ? q0 + 2 : u1;
      const int c0 = q0 * GU_UNIT;
      const int c1 = q1 * GU_UNIT < ic ? q1 * GU_UNIT : ic;
      float g[GU_UNIT], u[GU_UNIT], y[2 * GU_UNIT];
      for (int r = rb * 64; r < t && r < rb * 64 + 64; r++) {
        for (int q = q0; q < q1; q++) {
          psum_cols(NULL, srcs, n, mp, r, 2 * q * GU_UNIT, GU_UNIT, g);
          psum_cols(NULL, srcs, n, mp, r, (2 * q + 1) * GU_UNIT, GU_UNIT, u);
          glu_run(u, g, GU_UNIT, y + (q - q0) * GU_UNIT);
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
