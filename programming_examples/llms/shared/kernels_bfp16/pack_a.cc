// (c) Copyright 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// pack_a16(in, out, nkt): nkt K-tiles of a 16-row x (64 * nkt) bf16 block (row-major, row stride 64 * nkt) ->
// nkt x 1152 B of bfp16ebs8 in the GEMM's A-strip order [k1 8][m1 2][m0 8][k0 8] (groups of 8 along k share an
// exponent). Round to nearest even (the hardware's conversion). aie_api, Peano.
// The 8 x 8 block is gathered with eight 128-bit loads and aie::concat (aie::vector::insert of 8-lane pieces
// compiles to scalar extract / push).
#include <aie_api/aie.hpp>

extern "C" {
void pack_a16(bfloat16 *__restrict in, bfp16ebs8 *out, int nkt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o(out);
  const int rs = 64 * nkt;
  for (int kt = 0; kt < nkt; kt++)
    for (int k1 = 0; k1 < 8; k1++)
      for (int m1 = 0; m1 < 2; m1++) {
        const bfloat16 *p = in + (m1 * 8) * rs + kt * 64 + k1 * 8;
        aie::vector<bfloat16, 64> v =
            aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + rs), aie::load_v<8>(p + 2 * rs),
                        aie::load_v<8>(p + 3 * rs), aie::load_v<8>(p + 4 * rs), aie::load_v<8>(p + 5 * rs),
                        aie::load_v<8>(p + 6 * rs), aie::load_v<8>(p + 7 * rs));
        o.push(aie::accum<accfloat, 64>(v).template to_vector<bfp16ebs8>());
      }
}
}

extern "C" {
// pack_a16m(in, out, nkt, nm2): nm2 16-row slices of an (16 * nm2) x (64 * nkt) bf16 block -> [m2][kt][1152 B].
void pack_a16m(bfloat16 *__restrict in, bfp16ebs8 *out, int nkt, int nm2) {
  for (int m2 = 0; m2 < nm2; m2++)
    pack_a16(in + m2 * 16 * 64 * nkt, out + m2 * nkt * 1152 / sizeof(bfp16ebs8), nkt);
}
}
