// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Hy-Memory-30B-A3B MoE router (transformers' HYV3TopKRouter): on the float32
// router logits z of the N_EXPERTS experts,
//
//   s = sigmoid(z), the TOP_K experts of the largest s + bias (bias float32,
//   per expert, picks the experts only), weights s / (sum s + 1e-20) * 2.826
//   over those TOP_K.
//
// router.cc provides the router GEMV (router_mvm, router_zero). The logits
// buffer the router core reads holds [z (N_EXPERTS) | bias (N_EXPERTS) | flag
// (16)]: router_bias puts the bias and the flag there from the layer's bias
// block. A nonzero flag marks a dense layer, whose FFN the decode runs as TOP_K
// expert-shaped chunks in the first TOP_K expert slots: the router then picks
// those, each with weight 1.
//
// The sigmoid is computed in float32 on the vector unit (exp by range
// reduction and a polynomial, the reciprocal by Newton steps) rather than with
// the bf16 exp2 instruction: the bias decides between experts whose scores
// are close, so the scores need float32 accuracy.

#include "router.cc"

namespace {

constexpr float ROUTER_SCALE = 2.826f;
constexpr int V = 16;
using fvec = aie::vector<float, V>;
using ivec = aie::vector<int32_t, V>;

inline fvec fmul(fvec a, fvec b) {
  return aie::mul(a, b).template to_vector<float>();
}

// e^x, x in [-87, 87] (clamped): x log2(e) = n + f with n an integer and
// |f| <= 1, 2^f by its Taylor series to degree 9 (relative error < 1e-7),
// 2^n added to the exponent bits.
inline fvec exp_f32(fvec x) {
  x = aie::max(aie::min(x, 87.0f), -87.0f);
  fvec t = fmul(x, aie::broadcast<float, V>(1.44269504088896341f));
  ivec n = aie::to_fixed<int32_t>(t, 0);
  fvec f = aie::sub(t, aie::to_float<float>(n, 0));
  // 2^f = sum (f ln2)^k / k!, Horner in f
  constexpr float c[10] = {1.0f,
                           0.69314718055994531f,
                           0.24022650695910071f,
                           0.05550410866482158f,
                           0.00961812910762848f,
                           0.00133335581464284f,
                           0.00015403530393381f,
                           0.00001525273380405f,
                           0.00000132154867901f,
                           0.00000010178086009f};
  fvec p = aie::broadcast<float, V>(c[9]);
  for (int k = 8; k >= 0; k--)
    p = aie::add(fmul(p, f), aie::broadcast<float, V>(c[k]));
  ivec bits = aie::vector_cast<int32_t>(p);
  bits = aie::add(bits, aie::upshift(n, 23));
  return aie::vector_cast<float>(bits);
}

// 1 / d, d >= 1: a bit-pattern first guess, then three Newton steps
// r = r (2 - d r) (relative error < 1e-7)
inline fvec recip_f32(fvec d) {
  ivec b = aie::sub(aie::broadcast<int32_t, V>(0x7EF311C3),
                    aie::vector_cast<int32_t>(d));
  fvec r = aie::vector_cast<float>(b);
  for (int i = 0; i < 3; i++)
    r = fmul(r, aie::sub(aie::broadcast<float, V>(2.0f), fmul(d, r)));
  return r;
}

inline fvec sigmoid_f32(fvec z) {
  // -z as a product: Peano has no float vector negate on AIE2P
  fvec e = exp_f32(fmul(z, aie::broadcast<float, V>(-1.0f)));
  return recip_f32(aie::add(e, aie::broadcast<float, V>(1.0f)));
}

} // namespace

extern "C" {

// lg[N_EXPERTS ..] = the bias block's float32 bias and flag: the block is the
// layer's first router-weight transfer, [bias (N_EXPERTS) | flag | 0 ...] as
// float32 in bf16 slots.
void router_bias(bfloat16 *__restrict blk, float *__restrict lg) {
  const float *src = reinterpret_cast<const float *>(blk);
  for (int i = 0; i < N_EXPERTS + V; i += V)
    aie::store_v(lg + N_EXPERTS + i, aie::load_v<V>(src + i));
}

// index[0:TOP_K] = the experts picked, largest s + bias first, offset by
// a + N_EXPERTS b (this layer's first expert row); score[0:TOP_K] = their
// weights. lg as router_bias left it, with the logits in front; overwritten.
void router_topk_sig_at(float *__restrict lg, int32_t *__restrict index,
                        float *__restrict score, int32_t a, int32_t b) {
  const int32_t base = a + N_EXPERTS * b;
  float *s = lg; // sigmoid(z), in place
  float *bias = lg + N_EXPERTS;
  if (bias[N_EXPERTS] != 0.0f) { // a dense layer's chunks
    for (int i = 0; i < TOP_K; i++) {
      index[i] = base + i;
      score[i] = 1.0f;
    }
    return;
  }
  // sel = s + bias over the bias, s kept for the weights
  for (int i = 0; i < N_EXPERTS; i += V) {
    fvec sv = sigmoid_f32(aie::load_v<V>(s + i));
    aie::store_v(s + i, sv);
    aie::store_v(bias + i, aie::add(sv, aie::load_v<V>(bias + i)));
  }
  // TOP_K passes over the selection scores, each removing its pick. An
  // index array of N_EXPERTS would overflow the core's stack. On a tie the
  // lower expert wins.
  float *sel = bias;
  int pick[TOP_K];
  float sum = 0.0f;
  for (int i = 0; i < TOP_K; i++) {
    int max_j = 0;
    for (int j = 1; j < N_EXPERTS; j++)
      if (sel[j] > sel[max_j])
        max_j = j;
    pick[i] = max_j;
    sel[max_j] = -3.0e38f;
    sum += s[max_j];
  }
  const float k = ROUTER_SCALE / (sum + 1e-20f);
  for (int i = 0; i < TOP_K; i++) {
    index[i] = base + pick[i];
    score[i] = s[pick[i]] * k;
  }
}

} // extern "C"
