// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Qwen4's prefill attention on the host, as FastFlowLM's
// (qwen4_moe_forward.cpp attn_dense / attn_sparse): float32 throughout,
// AVX-512. A work item is a block of AQ query tokens times the AG query heads
// of one KV head (AR rows, token-major) against AK keys at a time, so a key
// block is loaded once for all its rows; a running max and sum per row. Tokens
// that see every key before them (no selection) go in dense blocks, the latest
// (most keys) first; tokens with an indexer selection go one per item over
// their selected keys. Included by q4_host.c.

#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

#define A_NQ 16
#define A_NKV 2
#define A_DH 256
#define AG (A_NQ / A_NKV)
#define AQ 16
#define AR (AQ * AG)
#define AK 64

typedef struct {
  float q[AR * A_DH];  // the rows' queries, scaled
  float kt[A_DH * AK]; // the key block, transposed [d][j]
  float v[AK * A_DH];
  float p[AR * AK]; // scores, then their exponentials
  float o[AR * A_DH];
  float m[AR], l[AR];
} attn_scr;

// rows r of tokens t0 + r / AG, heads kvh AG + r % AG; q [t][ldq]
static void ab_begin(const float *q, int ldq, int t0, int R, int kvh,
                     float scale, attn_scr *w) {
  const __m512 sc = _mm512_set1_ps(scale);
  for (int r = 0; r < R; r++) {
    const float *s = q + (long)(t0 + r / AG) * ldq + (kvh * AG + r % AG) * A_DH;
    for (int d = 0; d < A_DH; d += 16) {
      _mm512_store_ps(w->q + r * A_DH + d,
                      _mm512_mul_ps(_mm512_loadu_ps(s + d), sc));
      _mm512_store_ps(w->o + r * A_DH + d, _mm512_setzero_ps());
    }
    w->m[r] = -1e30f;
    w->l[r] = 0.0f;
  }
}

// keys j < nk of the block: rows pos[j] (or j0 + j without pos) of k and v
// [n][ldk], KV head kvh; k transposed, the rest of the block zeroed
static void ab_load(const float *k, const float *v, int ldk, int kvh,
                    const int *pos, int j0, int nk, attn_scr *w) {
  for (int j = 0; j < AK; j++) {
    if (j < nk) {
      long r = pos ? pos[j] : j0 + j;
      memcpy(w->v + j * A_DH, v + r * ldk + kvh * A_DH, A_DH * 4);
      const float *kr = k + r * ldk + kvh * A_DH;
      for (int d = 0; d < A_DH; d++)
        w->kt[d * AK + j] = kr[d];
    } else {
      memset(w->v + j * A_DH, 0, A_DH * 4);
      for (int d = 0; d < A_DH; d++)
        w->kt[d * AK + j] = 0.0f;
    }
  }
}

// w->p = scores of the R rows (a multiple of 4) against the key block
static void ab_scores(attn_scr *w, int R) {
  for (int r = 0; r < R; r += 4) {
    __m512 acc[4][4];
    for (int i = 0; i < 4; i++)
      for (int c = 0; c < 4; c++)
        acc[i][c] = _mm512_setzero_ps();
    for (int d = 0; d < A_DH; d++) {
      const float *kr = w->kt + d * AK;
      __m512 k0 = _mm512_load_ps(kr), k1 = _mm512_load_ps(kr + 16),
             k2 = _mm512_load_ps(kr + 32), k3 = _mm512_load_ps(kr + 48);
      for (int i = 0; i < 4; i++) {
        __m512 qv = _mm512_set1_ps(w->q[(r + i) * A_DH + d]);
        acc[i][0] = _mm512_fmadd_ps(qv, k0, acc[i][0]);
        acc[i][1] = _mm512_fmadd_ps(qv, k1, acc[i][1]);
        acc[i][2] = _mm512_fmadd_ps(qv, k2, acc[i][2]);
        acc[i][3] = _mm512_fmadd_ps(qv, k3, acc[i][3]);
      }
    }
    for (int i = 0; i < 4; i++)
      for (int c = 0; c < 4; c++)
        _mm512_store_ps(w->p + (r + i) * AK + c * 16, acc[i][c]);
  }
}

// row r's running max and sum over its first nv scores (masked ones at
// -1e30, at least one not), the rest zeroed; its output rescaled when the max
// grows
static void ab_softmax(attn_scr *w, int r, int nv) {
  float *pr = w->p + r * AK;
  float mx = w->m[r];
  for (int j = 0; j < nv; j++)
    mx = pr[j] > mx ? pr[j] : mx;
  const float alpha = expf(w->m[r] - mx);
  float sum = 0.0f;
  for (int j = 0; j < nv; j++)
    sum += (pr[j] = expf(pr[j] - mx));
  for (int j = nv; j < AK; j++)
    pr[j] = 0.0f;
  w->l[r] = w->l[r] * alpha + sum;
  w->m[r] = mx;
  if (alpha != 1.0f) {
    const __m512 av = _mm512_set1_ps(alpha);
    for (int d = 0; d < A_DH; d += 16)
      _mm512_store_ps(w->o + r * A_DH + d,
                      _mm512_mul_ps(_mm512_load_ps(w->o + r * A_DH + d), av));
  }
}

// o += p v over the block's nk keys
static void ab_pv(attn_scr *w, int R, int nk) {
  for (int r = 0; r < R; r += 4)
    for (int d0 = 0; d0 < A_DH; d0 += 64) {
      __m512 acc[4][4];
      for (int i = 0; i < 4; i++)
        for (int c = 0; c < 4; c++)
          acc[i][c] = _mm512_load_ps(w->o + (r + i) * A_DH + d0 + c * 16);
      for (int j = 0; j < nk; j++) {
        const float *vr = w->v + j * A_DH + d0;
        __m512 v0 = _mm512_load_ps(vr), v1 = _mm512_load_ps(vr + 16),
               v2 = _mm512_load_ps(vr + 32), v3 = _mm512_load_ps(vr + 48);
        for (int i = 0; i < 4; i++) {
          __m512 pv = _mm512_set1_ps(w->p[(r + i) * AK + j]);
          acc[i][0] = _mm512_fmadd_ps(pv, v0, acc[i][0]);
          acc[i][1] = _mm512_fmadd_ps(pv, v1, acc[i][1]);
          acc[i][2] = _mm512_fmadd_ps(pv, v2, acc[i][2]);
          acc[i][3] = _mm512_fmadd_ps(pv, v3, acc[i][3]);
        }
      }
      for (int i = 0; i < 4; i++)
        for (int c = 0; c < 4; c++)
          _mm512_store_ps(w->o + (r + i) * A_DH + d0 + c * 16, acc[i][c]);
    }
}

// o[t][h DH ..] = sigmoid(gate) * the rows' outputs / sums
static void ab_end(const float *g, int ldg, int t0, int R, int kvh, float *o,
                   int ldo, attn_scr *w) {
  for (int r = 0; r < R; r++) {
    const int t = t0 + r / AG, h = kvh * AG + r % AG;
    float *ot = o + (long)t * ldo + h * A_DH;
    const float *gt = g + (long)t * ldg + h * A_DH;
    const float inv = 1.0f / w->l[r];
    for (int d = 0; d < A_DH; d++)
      ot[d] = w->o[r * A_DH + d] * inv * (1.0f / (1.0f + expf(-gt[d])));
  }
}

// tokens t0 .. t0 + nq - 1 (at positions P0 + t) against every key up to
// their own
static void ab_dense(const float *q, int ldq, const float *g, int ldg,
                     const float *k, const float *v, int ldk, int P0, int t0,
                     int nq, int kvh, float scale, float *o, int ldo,
                     attn_scr *w) {
  const int R = nq * AG;
  ab_begin(q, ldq, t0, R, kvh, scale, w);
  const int last = P0 + t0 + nq - 1;
  for (int kb = 0; kb <= last; kb += AK) {
    const int nk = last + 1 - kb < AK ? last + 1 - kb : AK;
    ab_load(k, v, ldk, kvh, NULL, kb, nk, w);
    ab_scores(w, R);
    for (int r = 0; r < R; r++) {
      int nv = P0 + t0 + r / AG - kb + 1;
      nv = nv < nk ? nv : nk;
      if (nv <= 0)
        memset(w->p + r * AK, 0, AK * 4);
      else
        ab_softmax(w, r, nv);
    }
    ab_pv(w, R, nk);
  }
  ab_end(g, ldg, t0, R, kvh, o, ldo, w);
}

// token t against its n selected keys pos[0 .. n)
static void ab_sparse(const float *q, int ldq, const float *g, int ldg,
                      const float *k, const float *v, int ldk, const int *pos,
                      int n, int t, int kvh, float scale, float *o, int ldo,
                      attn_scr *w) {
  const int R = AG;
  ab_begin(q, ldq, t, R, kvh, scale, w);
  for (int kb = 0; kb < n; kb += AK) {
    const int nk = n - kb < AK ? n - kb : AK;
    ab_load(k, v, ldk, kvh, pos + kb, 0, nk, w);
    ab_scores(w, R);
    for (int r = 0; r < R; r++)
      ab_softmax(w, r, nk);
    ab_pv(w, R, nk);
  }
  ab_end(g, ldg, t, R, kvh, o, ldo, w);
}

// Prefill attention of L query tokens at positions P0 .. P0 + L - 1.
//   q, g  [L][ldq], [L][ldg] float: queries (normed, rotated) and the output
//         gate, head h at h DH
//   k, v  [P0 + L][ldk] float: every key and value up to the last token,
//         KV head h at h DH
//   sel   tokens td .. L - 1 select (idx_select): token t's keys are
//         sel[off[t] .. off[t + 1]); tokens before td see every key
//   o     [L][ldo] float: sigmoid(gate) * softmax(q k^T / sqrt(DH)) v
void attn_prefill(const float *q, int ldq, const float *g, int ldg,
                  const float *k, const float *v, int ldk, int P0, int L,
                  int td, const int *off, const int *sel, float *o, int ldo,
                  int nt) {
  static attn_scr *scr[256];
  const float scale = 1.0f / sqrtf((float)A_DH);
  const int nb = (td + AQ - 1) / AQ;
  const long dense = (long)nb * A_NKV, items = dense + (long)(L - td) * A_NKV;
#pragma omp parallel num_threads(nt)
  {
    const int me = omp_get_thread_num();
    if (!scr[me])
      scr[me] = aligned_alloc(64, sizeof(attn_scr));
    attn_scr *w = scr[me];
#pragma omp for schedule(dynamic, 1)
    for (long i = 0; i < items; i++) {
      if (i < dense) { // the latest block first: the most keys
        const int b = nb - 1 - (int)(i / A_NKV), kvh = (int)(i % A_NKV);
        const int nq = td - b * AQ < AQ ? td - b * AQ : AQ;
        ab_dense(q, ldq, g, ldg, k, v, ldk, P0, b * AQ, nq, kvh, scale, o, ldo,
                 w);
      } else {
        const long s = i - dense;
        const int t = td + (int)(s / A_NKV), kvh = (int)(s % A_NKV);
        ab_sparse(q, ldq, g, ldg, k, v, ldk, sel + off[t], off[t + 1] - off[t],
                  t, kvh, scale, o, ldo, w);
      }
    }
  }
}

// The indexer's selection of tokens t = 0 .. L - 1 (position P0 + t) that see
// more than topk complete pools of `pool` keys: the topk pools of highest
// score (ties to the lower pool), ascending, then the unfinished pool's keys.
//   score [L][lds]: token t's scores of its nv = (P0 + t + 1) / pool pools
//   off [L + 1], sel: token t's keys sel[off[t] .. off[t + 1]), none for a
//   token that selects nothing (sees every key); sel holds up to topk pool +
//   pool keys per token
void idx_select(const float *score, int lds, int P0, int L, int pool, int topk,
                int *off, int *sel, int nt) {
  off[0] = 0;
  for (int t = 0; t < L; t++) {
    const int nv = (P0 + t + 1) / pool;
    off[t + 1] =
        off[t] + (nv > topk ? topk * pool + (P0 + t + 1 - nv * pool) : 0);
  }
#pragma omp parallel num_threads(nt)
  {
    int cap = 0;
    int *idx = NULL;
    char *keep = NULL;
#pragma omp for schedule(dynamic, 4)
    for (int t = 0; t < L; t++) {
      const int nv = (P0 + t + 1) / pool;
      if (nv <= topk)
        continue;
      if (nv > cap) {
        cap = nv;
        idx = realloc(idx, cap * sizeof(int));
        keep = realloc(keep, cap);
      }
      const float *s = score + (long)t * lds;
      // the topk-th largest by (score desc, index asc): quickselect
      for (int b = 0; b < nv; b++)
        idx[b] = b;
      int lo = 0, hi = nv - 1;
      while (lo < hi) {
        const int pv = idx[(lo + hi) / 2];
        const float ps = s[pv];
        int i = lo, j = hi;
        while (i <= j) {
          while (s[idx[i]] > ps || (s[idx[i]] == ps && idx[i] < pv))
            i++;
          while (s[idx[j]] < ps || (s[idx[j]] == ps && idx[j] > pv))
            j--;
          if (i <= j) {
            int x = idx[i];
            idx[i++] = idx[j];
            idx[j--] = x;
          }
        }
        if (topk - 1 <= j)
          hi = j;
        else if (topk - 1 >= i)
          lo = i;
        else
          break;
      }
      for (int b = 0; b < nv; b++)
        keep[b] = 0;
      for (int b = 0; b < topk; b++)
        keep[idx[b]] = 1;
      int *p = sel + off[t];
      for (int b = 0; b < nv; b++)
        if (keep[b])
          for (int m = 0; m < pool; m++)
            *p++ = b * pool + m;
      for (int j = nv * pool; j <= P0 + t; j++)
        *p++ = j;
    }
    free(idx);
    free(keep);
  }
}
