// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host side of Qwen4's prefill: Qwen3.5's Gated DeltaNet mixer at this
// model's head counts (Qwen3.6's), its output gate a sigmoid of z.
#define NK 16
#define NV 32
#define GDN_SIGMOID_GATE
#include "../../qwen35_0_8b_q4nx/kernels/q35_host.c"

// y[0:rows] = w x, w bf16 [rows][cols] (cols a multiple of 16), x and y
// float32: the decode's n-gram key and value products (hc_host.Ple), as
// FastFlowLM's host takes them (qwen4_moe_forward.cpp ple_products).
void bf16_gemv(const uint16_t *w, const float *x, float *y, int rows, int cols,
               int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int r = 0; r < rows; r++) {
    const uint16_t *wr = w + (long)r * cols;
    float acc[16] = {0};
    for (int c = 0; c < cols; c += 16)
      for (int j = 0; j < 16; j++)
        acc[j] += bf2f(wr[c + j]) * x[c + j];
    float s = 0.f;
    for (int j = 0; j < 16; j++)
      s += acc[j];
    y[r] = s;
  }
}

// y[0:rows] = w x, all float32, w [rows][cols] (cols a multiple of 16): the
// head mixer's down and up products (hc_host.head_mix).
void f32_gemv(const float *w, const float *x, float *y, int rows, int cols,
              int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int r = 0; r < rows; r++) {
    const float *wr = w + (long)r * cols;
    float acc[16] = {0};
    for (int c = 0; c < cols; c += 16)
      for (int j = 0; j < 16; j++)
        acc[j] += wr[c + j] * x[c + j];
    float s = 0.f;
    for (int j = 0; j < 16; j++)
      s += acc[j];
    y[r] = s;
  }
}

#include <fcntl.h>
#include <unistd.h>

// n rows of row_bytes at file offsets off[] of fd into out, one pread each,
// in parallel: the n-gram table's 16 rows a token (hc_host.Ple), cold on
// disk more often than not, so the reads go to the device together rather
// than as one page fault after another.
int pread_rows(int fd, const long *off, int n, int row_bytes, uint8_t *out,
               int nt) {
  int bad = 0;
#pragma omp parallel for num_threads(nt) reduction(+ : bad)
  for (int i = 0; i < n; i++)
    bad += pread(fd, out + (long)i * row_bytes, row_bytes, off[i]) != row_bytes;
  return bad;
}

// the table's reads are random: no readahead
int fadvise_random(int fd) {
  return posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
}

// ---- the prefill's hyper-connection mixer on the host (reference.py mix /
// combine, FastFlowLM's hc_mix / hc_combine), float32, rows in parallel.
#include <math.h>
#define HC_N 4
#define HC_D 2048
#define HC_W (HC_N * HC_D)

static inline float hc_dot(const float *a, const float *b, int n) {
  float acc[16] = {0};
  for (int c = 0; c < n; c += 16)
    for (int j = 0; j < 16; j++)
      acc[j] += a[c + j] * b[c + j];
  float s = 0.f;
  for (int j = 0; j < 16; j++)
    s += acc[j];
  return s;
}

static inline float hc_sig(float v) { return 1.f / (1.f + expf(-v)); }

// xn = rms(res_s) norm_s for each of the HC streams of a row; with inject
// [HC][HC D], inj[k] = inject_k . xn / HC
void hc_norm_rows(const float *res, const float *norm, const float *inject,
                  float *xn, float *inj, int L, float eps, int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < L; i++) {
    const float *r = res + (long)i * HC_W;
    float *o = xn + (long)i * HC_W;
    for (int s = 0; s < HC_N; s++) {
      const float *rs = r + s * HC_D;
      const float inv = 1.f / sqrtf(hc_dot(rs, rs, HC_D) / HC_D + eps);
      for (int d = 0; d < HC_D; d++)
        o[s * HC_D + d] = rs[d] * inv * norm[s * HC_D + d];
    }
    if (inject)
      for (int k = 0; k < HC_N; k++)
        inj[(long)i * HC_N + k] =
            hc_dot(o, inject + (long)k * HC_W, HC_W) / HC_N;
  }
}

// x = mean over the streams of xn_s sigmoid(gate_s)
void hc_mix_rows(const float *xn, const float *gate, float *x, int L, int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < L; i++) {
    const float *a = xn + (long)i * HC_W, *g = gate + (long)i * HC_W;
    float *o = x + (long)i * HC_D;
    for (int d = 0; d < HC_D; d++) {
      float v = 0.f;
      for (int s = 0; s < HC_N; s++)
        v += a[s * HC_D + d] * hc_sig(g[s * HC_D + d]);
      o[d] = v / HC_N;
    }
  }
}

// res_s += 2 sigmoid(inj_s) out, in place
void hc_combine_rows(float *res, const float *out, const float *inj, int L,
                     int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < L; i++)
    for (int s = 0; s < HC_N; s++) {
      const float w = 2.f * hc_sig(inj[(long)i * HC_N + s]);
      float *r = res + (long)i * HC_W + s * HC_D;
      const float *o = out + (long)i * HC_D;
      for (int d = 0; d < HC_D; d++)
        r[d] += w * o[d];
    }
}

// hc_mix_rows with the gate read from the row-split GEMM's output tiles
// (shared/fused_prefill device.py _gemm_rs: bf16 [gnc][rounds][mg][hr][16]
// [64]), core row `slot`'s first t rows: x = mean over the streams of xn_s
// sigmoid(gate_s), without untiling the gate first.
void hc_mix_tiles(const float *xn, const uint16_t *c, int gnc, int rounds,
                  int mg, int hr, int slot, float *x, int t, int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int o = 0; o < t; o++) {
    const int g = o / 16, i = o % 16;
    const float *a = xn + (long)o * HC_W;
    float *dst = x + (long)o * HC_D;
    for (int d = 0; d < HC_D; d++)
      dst[d] = 0.f;
    for (int s = 0; s < HC_N; s++)
      for (int d0 = 0; d0 < HC_D; d0 += 64) {
        const int p = (s * HC_D + d0) / 64, r = p / gnc, tx = p % gnc;
        const uint16_t *src =
            c + ((((long)tx * rounds + r) * mg + g) * hr + slot) * 1024 +
            i * 64;
        for (int j = 0; j < 64; j++) {
          uint32_t u = (uint32_t)src[j] << 16;
          float gv;
          memcpy(&gv, &u, 4);
          dst[d0 + j] += a[s * HC_D + d0 + j] * hc_sig(gv);
        }
      }
    for (int d = 0; d < HC_D; d++)
      dst[d] *= 1.f / HC_N;
  }
}
