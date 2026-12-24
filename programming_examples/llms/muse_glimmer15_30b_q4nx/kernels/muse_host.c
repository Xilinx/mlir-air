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

// x[r] += rms(y[r]) * w, y the GEMM's output: nn N pieces gn wide (the last
// to d), each the sum of its nk K pieces' C buffers (srcs[npc * nk + kp],
// bf16 rows of stride ldc) in piece order. With wn, also the next GEMM's A
// (pack_row's, rows [0, Mp), past t zero) of rms(x[r]) * wn (eps en), as
// rms_pack_a packs it, while the row is in cache (FastFlowLM's
// add_norm_pack_groups).
void post_add(const uint16_t *const *srcs, int nk, int nn, int gn, long ldc,
              int t, int d, const float *w, float eps, float *x, long ldx,
              const float *wn, float en, int Mp, int kp, int npieces,
              uint8_t *const *dsts) {
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < (wn ? Mp : t); r++) {
    float y[d];
    if (r >= t) {
      pack_row(NULL, d, r, kp, npieces, dsts);
      continue;
    }
    for (int npc = 0; npc < nn; npc++) {
      int c0 = npc * gn, wd = d - c0 < gn ? d - c0 : gn;
      csum_run(srcs + npc * nk, nk, (long)r * ldc, wd, y + c0);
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
}

// FastFlowLM's rope_store_kv: per row of an attention chunk, the q | gate
// | k | v GEMM's output (the sum of its K pieces, nn N pieces gn wide of nk
// each as post_add takes them, rows r0 + r of the C buffers) rounded to bf16
// into qg (row stride ldq, w columns), then from it the nq q heads (rms with
// qn, rotary with the row's cos / sin unless cs is null) packed as bfp16 into
// q_out as hostops' q_bfp packs [nq][M][dh] (tiles of tq rows; rows [t, M)
// zero), the nkv k heads (rms with kn, rotary) to k_out and the v heads to
// v_out (bf16 [t, nkv dh]). q at column 0, k at kc, v at kc + nkv dh.
void qkv_post(const uint16_t *const *srcs, int nk, int nn, int gn, long ldc,
              int r0, int t, int w, int nq, int nkv, int dh, int kc,
              const float *qn, const float *kn, float eps, const float *cs,
              const float *sn, int hr, int M, int tq, uint8_t *q_out,
              uint16_t *qg, long ldq, uint16_t *k_out, uint16_t *v_out) {
  const int nt = M / tq, nblk = (tq / 8) * (dh / 8);
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < M; r++) {
    const int ti = r / tq, rr = r % tq;
    uint8_t *qd =
        q_out + 72L * nblk * ti + 72L * (rr / 8) * (dh / 8) + 9 * (rr % 8);
    if (r >= t) {
      for (int h = 0; h < nq; h++)
        for (int x = 0; x < dh / 8; x++)
          memset(qd + 72L * nblk * nt * h + 72 * x, 0, 9);
      continue;
    }
    float y[w];
    uint16_t *row = qg + (long)r * ldq, qr[nq * dh];
    for (int npc = 0; npc < nn; npc++) {
      int c0 = npc * gn, wd = w - c0 < gn ? w - c0 : gn;
      csum_run(srcs + npc * nk, nk, (long)(r0 + r) * ldc, wd, y + c0);
    }
    for (int j = 0; j < w; j++)
      row[j] = f2bf(y[j]);
    const float *c = cs ? cs + (long)r * hr : 0,
                *sv = cs ? sn + (long)r * hr : 0;
    int h2 = cs ? hr : 0;
    head_row(row, nq, dh, 0, qn, eps, c, sv, h2, 1.f, qr, dh);
    for (int h = 0; h < nq; h++)
      for (int x = 0; x < dh / 8; x++)
        bfp_group(qr + h * dh + 8 * x, 1, qd + 72L * nblk * nt * h + 72 * x);
    head_row(row + kc, nkv, dh, 0, kn, eps, c, sv, h2, 1.f,
             k_out + (long)r * nkv * dh, dh);
    head_row(row + kc + nkv * dh, nkv, dh, 0, 0, eps, 0, 0, 0, 1.f,
             v_out + (long)r * nkv * dh, dh);
  }
}

// The GLU of an N piece (columns [c0, c0 + w) of the down GEMM's K; w and c0
// whole 64-column blocks) packed straight into the down GEMM's A: u silu(g),
// u and g each the sum of its pieces (glu_c), rounded to bf16 and bfp16 as
// pack_a_f32 rounds them, into dsts[k / kp] (K pieces kp wide, row tiles of
// 64). Rows [0, t).
void glu_pack(const uint16_t *const *u, int nu, const uint16_t *const *g,
              int ng, long ldc, int t, int w, int c0, int kp,
              uint8_t *const *dsts) {
  const int kt = kp / 64;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++) {
    float su[w], sg[w], y[w];
    csum_run(u, nu, (long)r * ldc, w, su);
    csum_run(g, ng, (long)r * ldc, w, sg);
    glu_run(su, sg, w, y);
    long base = (long)(r / 64) * kt * GA_TILE +
                (((r % 64) / 16 * 8) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
    for (int b = 0; b < w / 64; b++) {
      int col = c0 + 64 * b;
      uint8_t *d = dsts[col / kp] + base + (long)((col % kp) / 64) * GA_TILE;
#ifdef __AVX512F__
      bfp_row_avx512(y + 64 * b, 8, d, 144);
#else
      for (int kb = 0; kb < 8; kb++) {
        uint16_t bb[8];
        for (int q = 0; q < 8; q++)
          bb[q] = f2bf(y[64 * b + kb * 8 + q]);
        bfp_group(bb, 1, d + 144L * kb);
      }
#endif
    }
  }
}

// The attention's output of heads [h0, h0 + nh), gated as q35_host.c's
// o_gate_tile gates it (bf16(o bf16(sigmoid(gate)))), packed straight into
// the o GEMM's A: a chunk's rows [0, t) at A row r0, columns h0 dh on (K
// pieces kp wide, dsts[i]; whole 64-column blocks). o [nh][M / tq] tiles of
// tq x dh as the attention cores write them, gate bf16 [t, ldg] (its column
// h0 dh first).
void o_gate_pack(const uint16_t *o, int t, int nh, int dh, int M, int tq,
                 int h0, const uint16_t *gate, int ldg, int r0, int kp,
                 uint8_t *const *dsts) {
  const int kt = kp / 64, n = nh * dh;
#pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
  for (int r = 0; r < t; r++) {
    float y[n];
    const uint16_t *g = gate + (long)r * ldg + (long)h0 * dh;
    for (int h = 0; h < nh; h++) {
      const uint16_t *b = o + (long)h * M * dh + (long)(r / tq) * tq * dh;
      for (int i0 = 0; i0 < dh; i0 += 8) {
        const uint16_t *src = b + t8(r % tq, i0, tq);
        for (int i = 0; i < 8; i++) {
          int c = h * dh + i0 + i;
          float sg = bf_f(f2bf(1.f / (1.f + vexp(-bf_f(g[c])))));
          y[c] = bf_f(f2bf(bf_f(src[i]) * sg));
        }
      }
    }
    int row = r0 + r;
    long base = (long)(row / 64) * kt * GA_TILE +
                (((row % 64) / 16 * 8) * 2 + (row % 16) / 8) * 72 +
                (row % 8) * 9;
    for (int b = 0; b < n / 64; b++) {
      int col = h0 * dh + 64 * b;
      uint8_t *d = dsts[col / kp] + base + (long)((col % kp) / 64) * GA_TILE;
#ifdef __AVX512F__
      bfp_row_avx512(y + 64 * b, 8, d, 144);
#else
      for (int kb = 0; kb < 8; kb++) {
        uint16_t bb[8];
        for (int q = 0; q < 8; q++)
          bb[q] = f2bf(y[64 * b + kb * 8 + q]);
        bfp_group(bb, 1, d + 144L * kb);
      }
#endif
    }
  }
}
