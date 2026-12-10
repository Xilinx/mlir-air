// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The HC core of the Qwen4 decode wave (its loops kept rolled: float32 vector
// math is many instructions, and the core's 16 KB of program memory holds
// both of a layer's mixers): the four residual streams res
// [HC][D] (float32) stay in its L1 for the wave, and it runs every
// hyper-connection step around the layers' sublayers and the n-gram (PLE)
// block, as FastFlowLM computes them (FLM_DLL/detail/qwen4_moe_npu/
// qwen4_moe_forward.cpp hc_mix, hc_combine, ple_block):
//
//   xn_s  = res_s / sqrt(mean(res_s^2) + eps) * norm_s       (hc_norm)
//   gate  = up . silu(down . xn / HC)   the GEMV array; hc_down_acc between
//           (down two streams at a time), the 1 / HC folded into its scales
//   x     = (1 / HC) sum_s xn_s * sigmoid(gate_s)            (hc_mix; the
//           array applies the sigmoid, mvm.cc q8h_step_sig)
//   inj_s = 2 sigmoid(inject_s . xn / HC)                     (hc_inject)
//   res_s += inj_s * out                                      (hc_combine)
//
// The up projection's rows come permuted so that round r (512 rows) holds
// columns 128 r .. 128 r + 127 of all four streams' gates, [stream][128]: the
// mix finishes x's columns there, with xn recomputed in float32 from res
// (FLM's lean path does the same). The inject dots run after x is sent, on
// res (only the combine needs them; the core waits for the sublayer then).
// Float32 products on the hot paths are mac16 / fmul16 / fma16 (f32_math.h:
// native bf16 hi/lo products, ~1e-5 relative; float32 multiplies are emulated).
// Host records are float32 [REC]: a stream of norm weights, a stream's inject
// weights for one target, a round's norm [HC][128], or a PLE record.
//
// st float32 [16]: [0, 4) 1 / rms of each stream, [4, 8) the inject sums,
// then the combine weights, [8, 12) the PLE gates, [12, 16) the PLE norm
// scales.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "aie_kernels/aie_kernel_utils.h"
#include "f32_math.h"

using bf16 = bfloat16;

// size over speed for what runs once a wave or only on the n-gram layer: the
// core's program memory holds every kernel
#define COLD __attribute__((minsize))

namespace {

constexpr int D = 2048, HC = 4, COLS = 128, PC = 256, PCH = D / PC;
constexpr int REC = 2560;      // a host record's floats (hc_host.REC)
constexpr int MIX_PER_REC = 4; // mix rounds' norm columns a record (hc_host)
constexpr float EPS = 1e-6f;
using namespace f32_math;

inline fvec load_f(const bf16 *p) {
  aie::accum<accfloat, V> a;
  a.from_vector(aie::load_v<V>(p));
  return a.template to_vector<float>();
}

inline aie::vector<bf16, V> to_bf(fvec v) {
  return aie::accum<accfloat, V>(v).template to_vector<bf16>();
}

inline fvec load_f_v(aie::vector<bf16, V> v) {
  aie::accum<accfloat, V> a;
  a.from_vector(v);
  return a.template to_vector<float>();
}

// sigmoid of a float32 vector at about sigmoid_native's accuracy: that of
// a's bf16 part h, corrected to first order by the rest l = a - h, s + s (1 -
// s) l (dropping l would err by (1 - s) |a| 2^-9 relative; the float32
// sigmoid_f32 is several times slower)
inline fvec sigmoid_fine(fvec a) {
  const aie::vector<bf16, V> h = to_bf(a);
  const fvec l = aie::sub(a, load_f_v(h));
  const fvec s = sigmoid_native(h);
  return fma16(s, fmul16(s, aie::sub(aie::broadcast<float, V>(1.0f), s)), l);
}

inline float sumsq(aie::accum<accfloat, V> a) {
  return aie::reduce_add(a.template to_vector<float>());
}

} // namespace

extern "C" {

// res_s = rec[0:D]: the wave's input
COLD void hc_load(float *__restrict res, float *__restrict rec, int s) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V)
    aie::store_v(res + s * D + i, aie::load_v<V>(rec + i));
}

// xn[D (s % 2) ..] = bf16(res_s / rms(res_s) * rec[0:D]); st[s] = 1 /
// rms(res_s): two streams to a buffer, the GEMV array's input
void hc_norm(bf16 *__restrict xn2, float *__restrict res, float *__restrict rec,
             float *__restrict st, int s) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *r = res + s * D;
  bf16 *xn = xn2 + (s & 1) * D;
  aie::accum<accfloat, V> a = aie::zeros<accfloat, V>();
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V) {
    fvec v = aie::load_v<V>(r + i);
    a = mac16(a, v, v);
  }
  const float inv = rsqrt_f32(sumsq(a) * (1.0f / D) + EPS);
  st[s] = inv;
  const fvec iv = aie::broadcast<float, V>(inv);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V)
    aie::store_v(xn + i, to_bf(fmul16(fmul16(aie::load_v<V>(r + i), iv),
                                      aie::load_v<V>(rec + i))));
}

// Part s of the down projection, the GEMV array's round u: [128 rows of
// stream 2 s | the same rows of stream 2 s + 1 | the next 128 rows of each]
// (hc_host.mixer_units): lo (float32) sums every row's partials over both
// parts, and after the second o = bf16(silu(lo)), the up projection's input
void hc_down_acc(bf16 *__restrict o, bf16 *__restrict u, float *__restrict lo,
                 int s) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  constexpr int N = 256, G = 128;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < N; i += V) {
    const int g = i / G, j = i % G;
    fvec v = aie::add(load_f(u + 2 * G * g + j), load_f(u + 2 * G * g + G + j));
    if (s)
      v = aie::add(v, aie::load_v<V>(lo + i));
    aie::store_v(lo + i, v);
  }
  if (s == HC / 2 - 1)
    AIE_LOOP_NO_UNROLL
  for (int i = 0; i < N; i += V) {
    fvec x = aie::load_v<V>(lo + i);
    aie::store_v(o + i, to_bf(fmul16(x, sigmoid_native(to_bf(x)))));
  }
}

// Inject record j = s HC + k of a mixer, after x is sent (the array runs the
// sublayer meanwhile): rec[0:D] = inject[k, stream
// s] * norm_s / HC, so st[4 + k] += st[s] (res_s . rec), = inject_k . xn /
// HC; after the last, the combine weights 2 sigmoid(that).
void hc_inject(float *__restrict res, float *__restrict rec,
               float *__restrict st, int j) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int s = j / HC, k = j % HC;
  const float *r = res + s * D;
  aie::accum<accfloat, V> a = aie::zeros<accfloat, V>();
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V)
    a = mac16(a, aie::load_v<V>(r + i), aie::load_v<V>(rec + i));
  const float d = st[s] * sumsq(a);
  st[4 + k] = s ? st[4 + k] + d : d;
  if (j == HC * HC - 1) {
    // lanes 4 .. 7 of 2 sigmoid(st) (1 / HC is in the weights; the
    // vector's other lanes unused)
    fvec v = sigmoid_f32(aie::load_v<V>(st));
    v = aie::add(v, v);
    AIE_LOOP_NO_UNROLL
    for (int q = 4; q < 4 + HC; q++)
      st[q] = v[q];
  }
}

// Round r of the mix: g = sigmoid of the gates (the array's, mvm.cc
// q8h_step_sig) of columns 128 r .. of each stream
// [HC][128], rec = the norm weights of MIX_PER_REC rounds, round r's
// [HC][128] at (r % MIX_PER_REC) HC 128: xo's columns.
void hc_mix(bf16 *__restrict xo, bf16 *__restrict g, float *__restrict res,
            float *__restrict rec, float *__restrict st, int r) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *nw = rec + (r % MIX_PER_REC) * HC * COLS;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < COLS; i += V) {
    fvec x = aie::zeros<float, V>();
    for (int s = 0; s < HC; s++) {
      fvec xn = fmul16(fmul16(aie::load_v<V>(res + s * D + COLS * r + i),
                              aie::broadcast<float, V>(st[s])),
                       aie::load_v<V>(nw + s * COLS + i));
      x = fma16(x, xn, load_f(g + s * COLS + i));
    }
    aie::store_v(xo + COLS * r + i,
                 to_bf(fmul16(x, aie::broadcast<float, V>(1.0f / HC))));
  }
}

// The shared expert's gate logit: o[0] = bf16(x . w), x = o (the mixed x,
// bf16 [D]), w = rec[0:D] (float32); the GLU core takes o[0] (Qwen3.6's
// shared_gate_dot, with x in the buffer the HC core sends everything in)
void hc_sgate(bf16 *__restrict o, float *__restrict rec) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  aie::accum<accfloat, V> a = aie::zeros<accfloat, V>();
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V)
    a = mac16(a, load_f(o + i), aie::load_v<V>(rec + i));
  o[0] = (bf16)sumsq(a);
}

// res_s[n r .. n r + n) += st[4 + s] o[0:n], every stream: round r of n
// outputs (the whole output at r = 0, n = D)
void hc_combine(float *__restrict res, bf16 *__restrict o, float *__restrict st,
                int r, int n) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int off = r * n;
  for (int s = 0; s < HC; s++) {
    const fvec w = aie::broadcast<float, V>(st[4 + s]);
    float *r = res + s * D + off;
    for (int i = 0; i < n; i += V)
      aie::store_v(r + i, fma16(aie::load_v<V>(r + i), load_f(o + i), w));
  }
}

// Row group rg % 16 of the routed experts' down projections (rg counts on
// through the turns), one expert a column (128 rows each), their routing
// weights already applied: res_s[128 (rg % 16) ..] += st[4 + s] sum_e
// u[128 e ..], every stream
void hc_combine_experts(float *__restrict res, bf16 *__restrict u,
                        float *__restrict st, int rg) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  constexpr int SL = 128;
  rg %= D / SL;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < SL; i += V) {
    fvec y = load_f(u + i);
    for (int e = 1; e < HC; e++)
      y = aie::add(y, load_f(u + e * SL + i));
    for (int s = 0; s < HC; s++) {
      float *r = res + s * D + SL * rg + i;
      aie::store_v(
          r, fma16(aie::load_v<V>(r), y, aie::broadcast<float, V>(st[4 + s])));
    }
  }
}

// The PLE gate of stream s: rec = [a_s (D) | mean(value^2)], a_s = rms(key_s)
// nk_s nq_s / sqrt(D) (the host's, from the token's n-gram rows), so that
// sc = a_s . res_s / rms(res_s); st[8 + s] = sigmoid(sign(sc) sqrt(max(|sc|,
// 1e-6))), st[12 + s] = st[8 + s] / sqrt(st[8 + s]^2 mean(value^2) + eps)
COLD void ple_gate(float *__restrict res, float *__restrict rec,
                   float *__restrict st, int s) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const float *r = res + s * D;
  aie::accum<accfloat, V> rr = aie::zeros<accfloat, V>();
  aie::accum<accfloat, V> ar = aie::zeros<accfloat, V>();
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < D; i += V) {
    fvec v = aie::load_v<V>(r + i);
    rr = mac16(rr, v, v);
    ar = mac16(ar, v, aie::load_v<V>(rec + i));
  }
  const float sc = sumsq(ar) * rsqrt_f32(sumsq(rr) * (1.0f / D) + EPS);
  const float m = sc > 1e-6f ? sc : (sc < -1e-6f ? -sc : 1e-6f);
  const float mag = m * rsqrt_f32(m);
  const float z = sc > 0.0f ? mag : (sc < 0.0f ? -mag : 0.0f);
  const float g = sigmoid_f32(aie::broadcast<float, V>(z))[0];
  st[8 + s] = g;
  st[12 + s] = g * rsqrt_f32(g * g * rec[D] + EPS);
}

// PLE chunk c (stream c / PCH, columns PC (c % PCH) ..): rec = [value, nc_s,
// the conv taps w0 .. w3, n_s at P - 9, P - 6, P - 3] there, [9][PC];
// res_s += value g_s + silu(acc), acc = w3 n + w0 h9 + w1 h6 + w2 h3, n =
// value st[12 + s] nc_s
COLD void ple_conv(float *__restrict res, float *__restrict rec,
                   float *__restrict st, int c) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int s = c / PCH;
  float *r = res + s * D + PC * (c % PCH);
  const fvec gs = aie::broadcast<float, V>(st[8 + s]);
  const fvec ns = aie::broadcast<float, V>(st[12 + s]);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < PC; i += V) {
    fvec v = aie::load_v<V>(rec + i);
    fvec n = fmul16(fmul16(v, ns), aie::load_v<V>(rec + PC + i));
    aie::accum<accfloat, V> acc = aie::zeros<accfloat, V>();
    acc = mac16(acc, aie::load_v<V>(rec + 5 * PC + i), n);
    for (int k = 0; k < 3; k++)
      acc = mac16(acc, aie::load_v<V>(rec + (2 + k) * PC + i),
                  aie::load_v<V>(rec + (6 + k) * PC + i));
    fvec a = acc.template to_vector<float>();
    aie::store_v(r + i, aie::add(aie::load_v<V>(r + i),
                                 fma16(fmul16(v, gs), a, sigmoid_fine(a))));
  }
}

// PLE record i of a layer: the gates (i < HC), then the chunks. Its last
// word is 1 on the n-gram layer; elsewhere the record is zeros, which add
// nothing, and the step returns at once.
COLD void ple_step(float *__restrict res, float *__restrict rec,
                   float *__restrict st, int i) {
  if (rec[REC - 1] == 0.0f)
    return;
  if (i < HC)
    ple_gate(res, rec, st, i);
  else
    ple_conv(res, rec, st, i - HC);
}

} // extern "C"
