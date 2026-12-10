// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The GLU core of the Qwen4 decode wave: Qwen3.6's MoE GLU kernels
// (moe_glu.cc), and the routed experts' GLU with each expert's routing
// weight applied before its down projection (down is linear): h = bf16(
// SiLU(gate) up score), one rounding, as moe_glu's h. The down projections'
// rounds then go to the HC core, which sums them into the residual streams.

#include "moe_glu.cc"

extern "C" {

// Experts' slice s of turn t: h[e][128 s ..] = SiLU(g[e]) u[e] score[4 t + e]
void glu_expert_round_sc(bf16 *__restrict h, bf16 *__restrict u,
                         bf16 *__restrict g, int s, float *__restrict score,
                         int t) {
  decode_round_nearest();
  for (int e = 0; e < NC; e++) {
    const aie::vector<float, V> sc =
        aie::broadcast<float, V>(score[NC * t + e]);
    for (int i = 0; i < SL; i += V) {
      aie::vector<bf16, V> gv = aie::load_v<V>(g + e * SL + i);
      aie::vector<bf16, V> act =
          aie::mul(gv, sigmoid(gv)).template to_vector<bf16>();
      aie::vector<float, V> hu = aie::mul(act, aie::load_v<V>(u + e * SL + i))
                                     .template to_vector<float>();
      aie::store_v(h + e * I + s * SL + i,
                   aie::mul(hu, sc).template to_vector<bf16>());
    }
  }
}

} // extern "C"
