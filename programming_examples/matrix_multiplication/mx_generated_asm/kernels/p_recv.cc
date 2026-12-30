// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gemm_mx_p_recv(p, port): a core's block of partial sums (MXINT8, 64 rows x 72
// bytes = 4608 bytes) from its input stream port 1 into p, for gemm_mx_inj or
// gemm_mx_s0i. The port number is fixed at 1; AIR passes the stream as an int.
// Four 128-byte reads an iteration, so that a read issues every cycle.
#include <aie_api/aie.hpp>
#include <cstdint>
extern "C" void gemm_mx_p_recv(int8_t *__restrict p, int32_t port) {
  bfloat16 *__restrict q = (bfloat16 *)p;
  for (int i = 0; i < 4608 / 128; i += 4) {
    aie::vector<bfloat16, 64> v[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++)
      v[k] = get_ss_v64bfloat16(1);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++)
      aie::store_v(q + 64 * (i + k), v[k]);
  }
}
