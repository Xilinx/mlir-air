// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// AIR-lock-stripped variant of the reference proj_main's GEMV inner loop
// (q4_npu_eXpress / the reference GEMV), split into separate zero /
// accumulate / flush entry points so the float accumulator y_acc is used by ops
// OUTSIDE the col-block (j) loop -- this keeps AIR from sinking the accumulator
// alloc into the j-loop (which would re-allocate it per col-block and destroy
// the accumulation). The accumulator is a caller-provided L1 buffer scoped to
// the row-block (i) loop: zeroed once, accumulated over all col-blocks, flushed
// once. NO in-kernel _lock_acquire -- AIR owns sync.
//
// Math matches the proj_main kernel: w = q*scale + min, y[r] = sum_c
// w[r,c]*x[c].
#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "model_spec.h"
#include "q4_k.h"

extern "C" {

// Zero the row-block accumulator (call once before the col-block loop).
void proj_qmm_zero(float *__restrict y_acc, int _arm) {
  aie_round_nearest_even();
  (void)_arm; // per-token RTP arm-gate operand (kept alive so AIR emits the arm
              // lock)
  zero_vectorized<float, Q4NX_ROW_BLOCK_SIZE>(y_acc);
}

// Accumulate ONE q4k block (32 rows x 256 cols) into y_acc (pure accumulate;
// y_acc must be pre-zeroed by proj_qmm_zero). The full activation x is RESIDENT
// (sent once, like the reference's broadcast x); this call reads col-block j
// from it.
//   x_full : full activation, K bf16 (resident)
//   j      : col-block index (reads x_full + j*256)
//   w      : one q4k block, 2560 bf16
//   (scales[8][32]++mins[8][32]++qs[2][256][8]) y_acc  : caller-provided float
//   accumulator (32), read-modify-written
void proj_qmm_acc(bf16 *__restrict x_full, int j, bf16 *__restrict w,
                  float *__restrict y_acc) {
  aie_round_nearest_even();
  constexpr int m = Q4NX_ROW_BLOCK_SIZE; // 32
  constexpr int k = Q4NX_COL_BLOCK_SIZE; // 256
  bf16 *x = x_full + j * k;
#ifndef Q4_0
  alignas(aie::vector_decl_align) bfloat16 b_col_reduce_add[k / 32]; // 8

  // per-group (32 cols) reduction of x, used for the +min term.
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_UNROLL_FULL
  for (int l = 0; l < k / 32; l++)
    AIE_LOOP_FLATTEN {
      b_col_reduce_add[l] = bf16(aie::reduce_add(aie::load_v<32>(x + 32 * l)));
    }

  _qmm_q4k_bf16<m, k>((q4k_block_t *)w, x, y_acc, b_col_reduce_add);
#else
  // Q4_0: scale-only (no +min term) -> no b_col_reduce, 3-arg form.
  _qmm_q4k_bf16<m, k>((q4k_block_t *)w, x, y_acc);
#endif
}

// the reference-streaming variant of proj_qmm_acc: x is ONE 256-element
// col-block (NOT the full resident activation). Matches the reference
// linear_proj_iD's x_ping/x_pong (a single COL_BLOCK pulled per (i,j) via
// ping-pong). Identical MAC; x_blk is x_full+j*256 already sliced by the DMA,
// so no j offset here.
//   x_blk : one col-block of the activation, 256 bf16
//   w     : one q4k block, 2560 bf16
//   y_acc : caller-provided float accumulator (32), read-modify-written
void proj_qmm_acc256(bf16 *__restrict x_blk, bf16 *__restrict w,
                     float *__restrict y_acc) {
  aie_round_nearest_even();
  constexpr int m = Q4NX_ROW_BLOCK_SIZE; // 32
  constexpr int k = Q4NX_COL_BLOCK_SIZE; // 256
#ifndef Q4_0
  alignas(aie::vector_decl_align) bfloat16 b_col_reduce_add[k / 32]; // 8

  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_UNROLL_FULL
  for (int l = 0; l < k / 32; l++)
    AIE_LOOP_FLATTEN {
      b_col_reduce_add[l] =
          bf16(aie::reduce_add(aie::load_v<32>(x_blk + 32 * l)));
    }

  _qmm_q4k_bf16<m, k>((q4k_block_t *)w, x_blk, y_acc, b_col_reduce_add);
#else
  // Q4_0: scale-only (no +min term) -> no b_col_reduce, 3-arg form.
  _qmm_q4k_bf16<m, k>((q4k_block_t *)w, x_blk, y_acc);
#endif
}

// Flush the accumulator to bf16 output (call once after the col-block loop).
void proj_qmm_flush(float *__restrict y_acc, bf16 *__restrict y_out) {
  aie_round_nearest_even();
  copy_float_to_bf16<Q4NX_ROW_BLOCK_SIZE>(y_out, y_acc);
}
}
