// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Qwen3.6's attention value kernel (attn_kv_q36.cc: attn_kv_blk with the
// masked keys' values zeroed) for scores from attn_qk_blk_sel, the
// sparse-attention indexer's selection: a key whose probability is 0 in every
// head (a dropped pool's, or one the window or L masks) has its value zeroed
// first, as attn_kv_blk_z does for the masked ones (BFP16 blocks of 8 keys
// share an exponent). A block of dropped pools only comes as probabilities 0
// and corrections 1, a no-op here. The selection itself is the qk side's.

#include "attn_kv_q36.cc"

extern "C" {

void attn_kv_blk_sel(bf16 *__restrict s_block, bf16 *__restrict v_block,
                     float *__restrict y_state, float *__restrict l_state,
                     int blk, int L) {
  // s_block [head][16 keys]: the keys no head gives weight
  aie::vector<bf16, 16> any = aie::zeros<bf16, 16>();
  for (int h = 0; h < Q_HEADS_PADDED_PER_CU; h++)
    any = aie::max(any, aie::abs(aie::load_v<16>(s_block + 16 * h)));
  const aie::vector<bf16, 8> zero = aie::zeros<bf16, 8>();
  for (int k = 0; k < 16; k++) {
    if ((float)any[k] != 0.0f)
      continue;
    bf16 *p = v_block + (k / 8) * (DH / 8) * 64 + (k % 8) * 8;
    for (int d8 = 0; d8 < DH / 8; d8++)
      aie::store_v(p + d8 * 64, zero);
  }
  attn_kv_blk_z(s_block, v_block, y_state, l_state, blk, L);
}

} // extern "C"
