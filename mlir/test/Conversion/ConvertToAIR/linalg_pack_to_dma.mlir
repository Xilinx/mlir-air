//===- linalg_pack_to_dma.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-copy-to-dma | FileCheck %s

// CHECK-LABEL: func.func @pack_2d
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd
func.func @pack_2d(%src: memref<256x64xbf16>, %dst: memref<4x1x64x64xbf16, 1>) {
  linalg.pack %src outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [64, 64] into %dst : memref<256x64xbf16> -> memref<4x1x64x64xbf16, 1>
  return
}

// CHECK-LABEL: func.func @pack_transposed
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd
func.func @pack_transposed(%src: memref<64x256xbf16>, %dst: memref<4x1x64x64xbf16, 1>) {
  linalg.pack %src outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [64, 64] into %dst : memref<64x256xbf16> -> memref<4x1x64x64xbf16, 1>
  return
}

// CHECK-LABEL: func.func @pack_4d
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd
func.func @pack_4d(%src: memref<1x1x64x64xbf16, 1>, %dst: memref<1x1x8x8x8x8xbf16, 2>) {
  linalg.pack %src outer_dims_perm = [0, 1, 3, 2] inner_dims_pos = [2, 3] inner_tiles = [8, 8] into %dst : memref<1x1x64x64xbf16, 1> -> memref<1x1x8x8x8x8xbf16, 2>
  return
}

// One tile along the packed dim, but outer_dims_perm moves it first: still a
// permutation, not a plain copy.
// CHECK-LABEL: func.func @pack_outer_perm_one_tile
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0, 0] [8, 4, 1, 1, 8] [8, 64, 64, 64, 1])
func.func @pack_outer_perm_one_tile(%src: memref<4x1x1x64xbf16, 1>, %dst: memref<8x4x1x1x8xbf16, 2>) {
  linalg.pack %src outer_dims_perm = [3, 0, 1, 2] inner_dims_pos = [3] inner_tiles = [8] into %dst : memref<4x1x1x64xbf16, 1> -> memref<8x4x1x1x8xbf16, 2>
  return
}

// CHECK-LABEL: func.func @pack_unit_outer_perm
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0] [2, 8, 1, 8] [8, 16, 8, 1])
func.func @pack_unit_outer_perm(%src: memref<8x2x8xbf16, 1>, %dst: memref<2x8x1x8xbf16, 2>) {
  linalg.pack %src outer_dims_perm = [1, 0, 2] inner_dims_pos = [2] inner_tiles = [8] into %dst : memref<8x2x8xbf16, 1> -> memref<2x8x1x8xbf16, 2>
  return
}

// CHECK-LABEL: func.func @unpack_outer_perm_one_tile
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0, 0] [4, 1, 1, 8, 8] [8, 8, 8, 32, 1])
func.func @unpack_outer_perm_one_tile(%src: memref<8x4x1x1x8xf32, 2>, %dst: memref<4x1x1x64xf32, 1>) {
  linalg.unpack %src outer_dims_perm = [3, 0, 1, 2] inner_dims_pos = [3] inner_tiles = [8] into %dst : memref<8x4x1x1x8xf32, 2> -> memref<4x1x1x64xf32, 1>
  return
}

// Several tiles per dim with a transposed outer order: expand + transpose.
// CHECK-LABEL: func.func @pack_outer_perm_tiled
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0] [4, 8, 8, 8] [8, 256, 32, 1])
func.func @pack_outer_perm_tiled(%src: memref<64x32xbf16, 1>, %dst: memref<4x8x8x8xbf16, 2>) {
  linalg.pack %src outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<64x32xbf16, 1> -> memref<4x8x8x8xbf16, 2>
  return
}

// CHECK-LABEL: func.func @unpack_outer_perm_tiled
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0] [8, 8, 4, 8] [64, 8, 512, 1])
func.func @unpack_outer_perm_tiled(%src: memref<4x8x8x8xbf16, 2>, %dst: memref<64x32xbf16, 1>) {
  linalg.unpack %src outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<4x8x8x8xbf16, 2> -> memref<64x32xbf16, 1>
  return
}

// A padded pack: the source moves and the DMA pads the rest with zeros. A
// [16, 4] block of A packed as [K/8, M/8, 8, 8] (a K tail's last 8-block):
// the source is [2, 8, 1, 4] once split, [1, 2, 8, 4] once transposed, and
// pads its innermost dim from 4 to 8.
// CHECK-LABEL: func.func @pack_padded_partial_tile
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0] [1, 2, 8, 4] [{{.*}}]) {pad_after = array<i32: 0, 0, 0, 4>, pad_before = array<i32: 0, 0, 0, 0>}
func.func @pack_padded_partial_tile(%src: memref<16x4xbf16, strided<[36, 1], offset: ?>, 1>, %dst: memref<1x2x8x8xbf16, 2>) {
  %zero = arith.constant 0.0 : bf16
  linalg.pack %src padding_value(%zero : bf16) outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<16x4xbf16, strided<[36, 1], offset: ?>, 1> -> memref<1x2x8x8xbf16, 2>
  return
}

// B's [4, 16] block packed as [N/8, K/8, 8, 8] (the K tail's last 8-block
// of B): K, the padded dim, is the tile's rows.
// CHECK-LABEL: func.func @pack_padded_b
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0, 0, 0] [2, 1, 4, 8] [8, 256, 64, 1]) {pad_after = array<i32: 0, 0, 4, 0>, pad_before = array<i32: 0, 0, 0, 0>}
func.func @pack_padded_b(%src: memref<4x16xbf16, strided<[64, 1], offset: ?>, 1>, %dst: memref<2x1x8x8xbf16, 2>) {
  %zero = arith.constant 0.0 : bf16
  linalg.pack %src padding_value(%zero : bf16) outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<4x16xbf16, strided<[64, 1], offset: ?>, 1> -> memref<2x1x8x8xbf16, 2>
  return
}

// A padded pack that is a plain transpose (each tiled dim one tile, the outer
// dims in order): the padding is the part of each tiled dim past the source.
// CHECK-LABEL: func.func @pack_padded_plain
// CHECK-NOT: linalg.pack
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0] [4, 8] [64, 1]) {pad_after = array<i32: 4, 0>, pad_before = array<i32: 0, 0>}
func.func @pack_padded_plain(%src: memref<4x8xbf16, strided<[64, 1], offset: ?>, 1>, %dst: memref<1x1x8x8xbf16, 2>) {
  %zero = arith.constant 0.0 : bf16
  linalg.pack %src padding_value(%zero : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<4x8xbf16, strided<[64, 1], offset: ?>, 1> -> memref<1x1x8x8xbf16, 2>
  return
}

// A padding value on a source of whole tiles pads nothing.
// CHECK-LABEL: func.func @pack_padding_value_no_pad
// CHECK: air.dma_memcpy_nd
// CHECK-NOT: pad_after
// CHECK: return
func.func @pack_padding_value_no_pad(%src: memref<16x8xbf16, 1>, %dst: memref<2x1x8x8xbf16, 2>) {
  %zero = arith.constant 0.0 : bf16
  linalg.pack %src padding_value(%zero : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<16x8xbf16, 1> -> memref<2x1x8x8xbf16, 2>
  return
}

// Not lowered: a nonzero padding value (the memtile pads with zeros), and a
// source that ends inside a tile after a whole one (two dims to pad).
// CHECK-LABEL: func.func @pack_padded_not_lowered
// CHECK: linalg.pack
// CHECK: linalg.pack
func.func @pack_padded_not_lowered(%src: memref<16x4xbf16, 1>, %src2: memref<12x8xbf16, 1>, %dst: memref<2x1x8x8xbf16, 2>) {
  %one = arith.constant 1.0 : bf16
  %zero = arith.constant 0.0 : bf16
  linalg.pack %src padding_value(%one : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<16x4xbf16, 1> -> memref<2x1x8x8xbf16, 2>
  linalg.pack %src2 padding_value(%zero : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<12x8xbf16, 1> -> memref<2x1x8x8xbf16, 2>
  return
}

// A padded pack of a contiguous view of the whole buffer: the source pattern
// stays explicit, as the padding is given per dimension of it.
// CHECK-LABEL: func.func @pack_padded_contiguous
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[0, 0] [4, 8] [8, 1]) {pad_after = array<i32: 4, 0>, pad_before = array<i32: 0, 0>}
func.func @pack_padded_contiguous(%buf: memref<32xbf16, 1>, %dst: memref<1x1x8x8xbf16, 2>) {
  %zero = arith.constant 0.0 : bf16
  %v = memref.expand_shape %buf [[0, 1]] output_shape [4, 8] : memref<32xbf16, 1> into memref<4x8xbf16, 1>
  linalg.pack %v padding_value(%zero : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<4x8xbf16, 1> -> memref<1x1x8x8xbf16, 2>
  return
}

// Not lowered: inner tiles in another order than the source's dims, a
// padding value of -0.0 (the DMA pads with +0.0), and padding past what a DMA
// can express.
// CHECK-LABEL: func.func @pack_padded_not_lowered_2
// CHECK: linalg.pack
// CHECK: linalg.pack
// CHECK: linalg.pack
func.func @pack_padded_not_lowered_2(%src: memref<4x8xbf16, 1>, %dst: memref<1x1x8x8xbf16, 2>, %src2: memref<1xf32, 1>, %dst2: memref<1x65537xf32, 2>) {
  %zero = arith.constant 0.0 : bf16
  %nz = arith.constant -0.0 : bf16
  %zero32 = arith.constant 0.0 : f32
  linalg.pack %src padding_value(%zero : bf16) inner_dims_pos = [1, 0] inner_tiles = [8, 8] into %dst : memref<4x8xbf16, 1> -> memref<1x1x8x8xbf16, 2>
  linalg.pack %src padding_value(%nz : bf16) inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dst : memref<4x8xbf16, 1> -> memref<1x1x8x8xbf16, 2>
  linalg.pack %src2 padding_value(%zero32 : f32) inner_dims_pos = [0] inner_tiles = [65537] into %dst2 : memref<1xf32, 1> -> memref<1x65537xf32, 2>
  return
}
