// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The GLU core's kernels: Qwen3.6-35B-A3B's (moe_glu.cc, ffn.cc), and the
// speculative decode's two-token GLU. The RMS core's norms, residual adds and
// round copies are air.api ops.

#include "moe_glu.cc"

extern "C" {

// Two tokens' rounds (the speculative decode's verify pass): a round is
// [column][core][token][32 rows], column c holding the 128-row group 4 j + c.
constexpr int TB = 32; // a core's rows of a block

// GLU round j of a K half: h[t][256 j ..] = SiLU(gate) * up of both slices
// [up 2j, gate 2j, up 2j+1, gate 2j+1], for tokens t = 0, 1; h is
// [2][half_len]
void glu2_round(bf16 *__restrict h, bf16 *__restrict rnd, int j, int half_len) {
  for (int t = 0; t < 2; t++)
    for (int s = 0; s < 2; s++)
      for (int r = 0; r < NC; r++) {
        const bf16 *u = rnd + (((2 * s) * NC + r) * 2 + t) * TB;
        const bf16 *g = rnd + (((2 * s + 1) * NC + r) * 2 + t) * TB;
        bf16 *y = h + t * half_len + 2 * SL * j + SL * s + TB * r;
        for (int i = 0; i < TB; i += V) {
          aie::vector<bf16, V> gv = aie::load_v<V>(g + i);
          aie::vector<bf16, V> act =
              aie::mul(gv, sigmoid(gv)).template to_vector<bf16>();
          aie::store_v(
              y + i,
              aie::mul(act, aie::load_v<V>(u + i)).template to_vector<bf16>());
        }
      }
}

// does nothing: a core whose loop calls no kernel compiles to a self-call,
// which the stack measurement takes for recursion
void core_tick(bf16 *__restrict x) { (void)x; }

} // extern "C"
