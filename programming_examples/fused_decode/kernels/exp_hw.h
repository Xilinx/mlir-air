// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef __EXP_HW_H__
#define __EXP_HW_H__

#include "typedef.hpp"

// e^x for bf16 x, from the cores' exp2. log2(e) is split into a bf16 pair so
// that x log2(e) keeps f32 precision.
static inline aie::accum<accfloat, 16> exp_hw(aie::vector<bf16, 16> x) {
  aie::accum<accfloat, 16> t = aie::mul(x, (bf16)1.4453125f);
  t = aie::mac(t, x, (bf16)-0.002617459f);
  aie::vector<bf16, 16> e = aie::exp2<bfloat16>(t.template to_vector<float>());
  // The exp2 returns 2^n (1 + f) for 2^(n + f). Scale it by a quadratic fit of
  // 2^f / (1 + f) in the mantissa 1 + f.
  aie::vector<bf16, 16> m =
      aie::bit_or(aie::bit_and(e.template cast_to<uint16>(),
                               aie::broadcast<uint16, 16>(0x007F)),
                  aie::broadcast<uint16, 16>(0x3F80))
          .template cast_to<bf16>();
  aie::accum<accfloat, 16> ca;
  ca.from_vector(aie::broadcast<bf16, 16>((bf16)-0.666678f));
  ca = aie::mac(ca, m, (bf16)0.225742f);
  aie::vector<bf16, 16> c = ca.template to_vector<bf16>();
  ca.from_vector(aie::broadcast<bf16, 16>((bf16)1.434497f));
  ca = aie::mac(ca, c, m);
  c = ca.template to_vector<bf16>();
  e = aie::mul(e, c).template to_vector<bf16>();
  // Exactly 1 at x = 0: the softmax's correction for a block that leaves the
  // running max where it was, which must keep the earlier keys' weight.
  e = aie::select(e, aie::broadcast<bf16, 16>((bf16)1.0f),
                  aie::eq(x, aie::zeros<bf16, 16>()));
  aie::accum<accfloat, 16> a;
  a.from_vector(e);
  return a;
}

#endif // __EXP_HW_H__
