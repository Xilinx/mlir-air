// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Muse Glimmer's own steps of its prefill (shared/fused_prefill/rt_prefill.py's
// hooks): the q | gate | k | v GEMM's output into the attention's operands,
// and the output gate into the o GEMM's A.
#include "../../shared/fused_prefill/kernels/rt_hostops.c"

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
// buffers, psum_run's, rows R + r of the prompt, [0, t); the rest of the
// chunk's 64-row blocks zero) summed into qg, then q (rms with qn, rotary, *
// qscale) packed as its qp [nq][nb][9216 B], k (rms with kn, rotary) and v to
// k_out / v_out (bf16 [t, nkv dh]) and both into its kvp [nkv][nb][K |
// V^T][9216 B] (dh 128: K one operand of 16 column groups, V^T two of 8 key
// groups).
void qkv_post_fa(const float *acc, const uint16_t *const *srcs, int nk, long mp,
                 int r0, int R, int t, int w, int nq, int nkv, int kc,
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
