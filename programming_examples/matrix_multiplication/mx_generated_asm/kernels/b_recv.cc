// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gemm_mx_b_recv(b, port, bytes, off): a core's B panel of a K pass (bytes, a
// multiple of 512, in the order gemm_mx's segments read it) from its input
// stream port 1 into b + off. The port number is fixed at 1; AIR passes the
// stream as an int. Four 128-byte reads an iteration, so that a read issues
// every cycle.
#include <aie_api/aie.hpp>
#include <cstdint>
extern "C" void gemm_mx_b_recv(int8_t *__restrict b, int32_t port,
                               int32_t bytes, int32_t off) {
  bfloat16 *__restrict q = (bfloat16 *)(b + off);
  for (int i = 0; i < bytes / 128; i += 4) {
    aie::vector<bfloat16, 64> v[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++)
      v[k] = get_ss_v64bfloat16(1);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++)
      aie::store_v(q + 64 * (i + k), v[k]);
  }
}
