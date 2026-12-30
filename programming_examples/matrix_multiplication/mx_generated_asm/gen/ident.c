// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gemm_mx_ident(b): the 64 x 64 identity matrix as one MXINT8 K chunk of B (32
// vectors of 4 blocks of (exponent, 32 elements); vector j holds columns 2j and
// 2j + 1). gemm_mx_inj multiplies the partial sums by it.
void gemm_mx_ident(signed char *b) {
  for (int j = 0; j < 32; j++) {
    signed char *v = b + j * 132;
    for (int i = 0; i < 132; i++)
      v[i] = 0;
    for (int k = 0; k < 4; k++)
      v[k * 33] = 127; // 2^0
    for (int c = 0; c < 2; c++) {
      int col = 2 * j + c;
      v[(2 * c + col / 32) * 33 + 1 + col % 32] = 64; // 1.0: 6 fraction bits
    }
  }
}
