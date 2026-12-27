// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The MVM cores' MXFP4 kernels: FLM's MVM cores run every projection of a
// GPT-OSS layer, the MXFP4 experts through mvm_mxfp4 (the Q4_1 attention
// projections are mvm_core.py's air.api ops).

#include "mvm_mxfp4.cc"

extern "C" {

// One weight block of a round, cb its column block; the round's first block
// starts the accumulator. Lets a core loop over a phase's blocks in pairs.
void mxfp4_step(bfloat16 *__restrict x_full, uint8_t *__restrict w,
                float *__restrict y_acc, int cb) {
  if (cb == 0)
    mxfp4_bias_init(w, y_acc);
  mxfp4_acc128_x(x_full, w, y_acc, cb);
}

} // extern "C"
