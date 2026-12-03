// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The attention cores of layers24.py: attn16.cc (included unchanged) with the
// wave's scalars picked on the core. Even layers slide (window 128, blocks
// from b0s, ns of them), odd layers are full (blocks from 0, nf).

#include "attn16.cc"

extern "C" {

GLUE void a24_setup(int32_t *__restrict st, int32_t pos, int32_t b0s,
                    int32_t ns, int32_t nf, int32_t lay) {
  const bool sliding = (lay & 1) == 0;
  st[S_P] = pos;
  st[S_WIN] = sliding ? 128 : 0;
  st[S_BLK] = sliding ? b0s : 0;
  st[4] = sliding ? ns : nf;
}

// every layer from block 0 (the stream is 0 .. nf), the window by the mask
GLUE void a24_setup_full(int32_t *__restrict st, int32_t pos, int32_t b0s,
                         int32_t ns, int32_t nf, int32_t lay) {
  st[S_P] = pos;
  st[S_WIN] = (lay & 1) == 0 ? 128 : 0;
  st[S_BLK] = 0;
  st[4] = nf;
}

// the spare memtile writes each h-path chunk [4 cores][2 limbs][288 B] into
// its buffer as [2 limbs][4 cores][288 B] (moe16's h pieces); o chunks are
// [2 limbs][4 quarters][288 B], so they go out as [quarter][limb]: the 4
// chunks of ob permuted in place through a one-chunk scratch
GLUE void a24_perm(int32_t *__restrict ob, int32_t *__restrict tmp) {
  uint8_t *o = (uint8_t *)ob, *t = (uint8_t *)tmp;
  for (int c = 0; c < 4; c++) {
    uint8_t *ch = o + 2304 * c;
    for (int i = 0; i < 2304; i += 32)
      aie::store_v(t + i, aie::load_v<32>(ch + i));
    for (int q = 0; q < 4; q++)
      for (int l = 0; l < 2; l++)
        for (int i = 0; i < 288; i += 32)
          aie::store_v(ch + (q * 2 + l) * 288 + i,
                       aie::load_v<32>(t + (l * 4 + q) * 288 + i));
  }
}

// a buffer the cascade filled, written once so the DMA sends a produced
// buffer (AIR does not count a cascade get as a writer)
GLUE void a24_touch(int32_t *__restrict b) { b[1023] = b[1023]; }

// the h path's padding after the pair's o: a write, so the buffer is produced
// again before it is sent a third time
GLUE void a24_pad(int32_t *__restrict ob) { ob[0] = 0; }

} // extern "C"
