// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// float32 exp, reciprocal, sigmoid and 1 / sqrt on the AIE2P vector unit:
// exp by range reduction and a polynomial, the reciprocal by Newton steps
// (relative error < 1e-7 each), for where the bf16 exp2 instruction's error
// (about 0.4%) is too much: a router's scores, a gate that scales a residual.
// Moved from Hy-Memory's router_hy.cc.
// With -DDECODE_F32_ACT, ffn.cc's, gate.cc's and gdn_prep.cc's activations
// (sigmoid, SiLU, exp) use these instead of the tanh and exp2 instructions
// (ffn.cc's and gate.cc's sigmoid: sigmoid_native).

#ifndef F32_MATH_H
#define F32_MATH_H

#include <aie_api/aie.hpp>

namespace f32_math {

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

// a * b of float32 vectors from native bf16 products: each operand split
// into bf16 hi + lo (16 significant bits), hi*hi + hi*lo + lo*hi accumulated
// in float32: relative error ~1e-5 (float32 multiplies are emulated on
// AIE2P). mac16 adds the product to an accumulator.
inline aie::accum<accfloat, V> mac16(aie::accum<accfloat, V> acc, fvec a,
                                     fvec b) {
  aie::accum<accfloat, V> t;
  t.from_vector(a);
  const aie::vector<bfloat16, V> ah = t.template to_vector<bfloat16>();
  t.from_vector(ah);
  t = aie::sub(aie::accum<accfloat, V>(a), t.template to_vector<float>());
  const aie::vector<bfloat16, V> al = t.template to_vector<bfloat16>();
  t.from_vector(b);
  const aie::vector<bfloat16, V> bh = t.template to_vector<bfloat16>();
  t.from_vector(bh);
  t = aie::sub(aie::accum<accfloat, V>(b), t.template to_vector<float>());
  const aie::vector<bfloat16, V> bl = t.template to_vector<bfloat16>();
  acc = aie::mac(acc, ah, bh);
  acc = aie::mac(acc, ah, bl);
  return aie::mac(acc, al, bh);
}

inline fvec fmul16(fvec a, fvec b) {
  return mac16(aie::zeros<accfloat, V>(), a, b).template to_vector<float>();
}

// c + a * b, as mac16
inline fvec fma16(fvec c, fvec a, fvec b) {
  return mac16(aie::accum<accfloat, V>(c), a, b).template to_vector<float>();
}

// sigmoid(x) of bf16 x from the vector unit's native operations only (bf16
// products into float32 accumulators, integer adds on the bits): no float32
// multiplies (emulated on AIE2P), float <-> int conversions or inv, which
// run per lane. w = -x log2(e), exact from two bf16 parts of log2(e); n =
// round(w) by bf16(w + 192); 2^f, f = w - n split into bf16 hi + lo, by a
// quartic; 2^n an exact bf16 power of two from its bits; 1 / (1 + 2^w) by a
// bit-pattern guess and two Newton steps, d and r split into bf16 hi + lo.
// Needs round-to-nearest-even (conv_even): the integer part is a bf16
// rounding.
inline fvec sigmoid_native(aie::vector<bfloat16, V> x) {
  using bv = aie::vector<bfloat16, V>;
  using av = aie::accum<accfloat, V>;
  using iv = aie::vector<int16_t, V>;
  auto bf = [](av a) { return a.template to_vector<bfloat16>(); };
  auto cst = [](float c) {
    av a;
    a.from_vector(aie::broadcast<float, V>(c));
    return a;
  };
  auto accb = [](bv v) {
    av a;
    a.from_vector(v);
    return a;
  };
  x = aie::max(aie::min(x, (bfloat16)40.0f), (bfloat16)-40.0f);
  av w = aie::mul(x, (bfloat16)-1.4453125f); // -bf16(log2 e)
  w = aie::mac(w, x, (bfloat16)(1.4453125f - 1.44269504088896341f));
  av m = aie::add(w, cst(192.0f));
  bv mb = bf(m); // 192 + round(w), in [134, 250]
  av f = aie::sub(m, accb(mb));
  bv fh = bf(f);
  bv fl = bf(aie::sub(f, accb(fh)));
  // 2^f, |f| <= 1/2: 1 + f (c1 + f (c2 + f (c3 + f c4)))
  av t = aie::add(aie::mul(fh, (bfloat16)0.0096181f), cst(0.0555041f));
  t = aie::add(aie::mul(fh, bf(t)), cst(0.2402265f));
  t = aie::add(aie::mul(fh, bf(t)), cst(0.6931472f));
  bv th = bf(t);
  bv tl = bf(aie::sub(t, accb(th)));
  av p = aie::mac(aie::mac(aie::mac(cst(1.0f), fh, th), fh, tl), fl, th);
  bv ph = bf(p);
  bv pl = bf(aie::sub(p, accb(ph)));
  // 2^n: n + 127 in the exponent bits of an exact bf16
  iv n = aie::sub(aie::vector_cast<int16_t>(mb),
                  aie::broadcast<int16_t, V>(0x4340 - 127));
  bv sc = aie::vector_cast<bfloat16>(aie::upshift(n, 7));
  av d = aie::mac(aie::mac(cst(1.0f), ph, sc), pl, sc); // 1 + 2^w
  bv dh = bf(d);
  bv dl = bf(aie::sub(d, accb(dh)));
  bv r0 = aie::vector_cast<bfloat16>(aie::sub(
      aie::broadcast<int16_t, V>(0x7EF3), aie::vector_cast<int16_t>(dh)));
  av q = aie::msc(aie::msc(cst(1.0f), dh, r0), dl, r0);
  av r = aie::mac(accb(r0), r0, bf(q));
  bv rh = bf(r);
  bv rl = bf(aie::sub(r, accb(rh)));
  q = aie::msc(aie::msc(aie::msc(cst(1.0f), dh, rh), dh, rl), dl, rh);
  r = aie::mac(r, rh, bf(q));
  return r.template to_vector<float>();
}

// Not inlined: called from many kernels of one core, its code is shared.
__attribute__((noinline)) inline fvec sigmoid_f32(fvec z) {
  // -z as a product: Peano has no float vector negate on AIE2P
  fvec e = exp_f32(fmul(z, aie::broadcast<float, V>(-1.0f)));
  return recip_f32(aie::add(e, aie::broadcast<float, V>(1.0f)));
}

// 1 / sqrt(m), m > 0: the vector unit's estimate and two Newton steps
// y (1.5 - 0.5 m y^2). Not inlined: inlined into some callers, Peano emits a
// float vector multiply it cannot legalize (G_FMUL <16 x s32>).
__attribute__((noinline)) inline float rsqrt_f32(float m) {
  fvec mv = aie::broadcast<float, V>(m);
  fvec y = aie::invsqrt(mv);
  for (int i = 0; i < 2; i++) {
    fvec t = fmul(fmul(y, y), mv); // m y^2
    y = fmul(y, aie::sub(aie::broadcast<float, V>(1.5f),
                         fmul(t, aie::broadcast<float, V>(0.5f))));
  }
  return y[0];
}

} // namespace f32_math

#endif // F32_MATH_H
