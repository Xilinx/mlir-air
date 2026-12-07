// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A core of drafter_npu_head.py (the target's Q4_1 LM head for 8 rows in one
// dispatch over all 32 cores): its row blocks in chunks of 22, per chunk the
// 23 x chunks once, each against the chunk's 22 blocks of that column block
// (q41_b8.cc, included unchanged), then the 22 row blocks out.
//
// acc: f32 [22][256]; cnt, int32 [16]: XP, WP (the two S2MM BD rings'
// buffer parity) and the loop bounds as run-time values.

#include "b8_common.h"
namespace q41ns {
#include "q41_b8.cc"
}

namespace {
enum { XP = 0, WP, K9 = 8, K22, K23 };
}

#define GLUE __attribute__((minsize))

extern "C" {

GLUE void hd_init(int32_t *__restrict cnt) {
  for (int i = 0; i < 16; i++)
    cnt[i] = 0;
  cnt[K9] = 9;
  cnt[K22] = 22;
  cnt[K23] = 23;
}

GLUE void hd_zero(float *__restrict acc) {
  for (int i = 0; i < 22 * 256; i += 32)
    aie::store_v(acc + i, aie::zeros<float, 32>());
}

// an x chunk in: copy to xc (the DMA buffer is released at once)
GLUE void hd_x(uint8_t *__restrict x, uint8_t *__restrict xc,
               int32_t *__restrict cnt) {
  for (int i = 0; i < 2304; i += 64)
    aie::store_v(xc + i, aie::load_v<64>(x + i));
  cnt[XP] ^= 1;
}

void hd_blk(uint8_t *__restrict xc, uint8_t *__restrict w,
            float *__restrict acc, int32_t *__restrict cnt, int32_t j) {
  q41ns::q41_b8_block(xc, w, acc + 256 * j);
  cnt[WP] ^= 1;
}

GLUE void hd_flush(float *__restrict acc, float *__restrict y, int32_t j) {
  q41ns::q41_b8_flush(acc + 256 * j, y);
}

} // extern "C"
