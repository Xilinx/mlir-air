//===- split_launch_for_padding_b_k_rows.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s

// B's L2 buffer is 64 (K) x 64 (N) and its L2->L1 put packs it as
// [N/8][K][8]: sizes [8, 64, 8], strides [8, 64, 1]. The K extent (dim 1)
// equals the N chunk, so only the strides tell that N is dim 0 (blocks of 8)
// with dim 2.
// N=504, N_TILE=256 -> the last N-block has 248 columns; of its four 64-wide
// B chunks the last has 56: dim 0 becomes 7 blocks, padded by 1. M=256 is
// tile-aligned.

module {
  air.channel @channel_A_l3 [1, 1]
  air.channel @channel_A_l2l1 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_B_l3 [4, 1]
  air.channel @channel_B_l2l1_0 [1, 1] {broadcast_shape = [2, 1]}
  air.channel @channel_B_l2l1_1 [1, 1] {broadcast_shape = [2, 1]}
  air.channel @channel_B_l2l1_2 [1, 1] {broadcast_shape = [2, 1]}
  air.channel @channel_B_l2l1_3 [1, 1] {broadcast_shape = [2, 1]}
  air.channel @channel_C [1, 1]

  func.func @matmul_b_k_rows(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    air.launch (%arg9, %arg10, %arg11) in (%arg12=%c2, %arg13=%c2, %arg14=%c1) args(%arg15=%arg0, %arg16=%arg1, %arg17=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 256, 504, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c256 = arith.constant 256 : index
      %c504 = arith.constant 504 : index

      %offset_a = arith.muli %arg9, %c128 : index
      %offset_b = arith.muli %arg10, %c256 : index

      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%arg15[%offset_a, %c0_0] [%c64, %c64] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[%c0_0, %c0_0] (%arg16[%c0_0, %offset_b] [%c64, %c64] [%c504, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
      %b1 = air.channel.put async @channel_B_l3[%c1_0, %c0_0] (%arg16[%c0_0, %offset_b] [%c64, %c64] [%c504, %c1_0]) {id = 3 : i32} : (memref<*xbf16>)
      %b2 = air.channel.put async @channel_B_l3[%c2_0, %c0_0] (%arg16[%c0_0, %offset_b] [%c64, %c64] [%c504, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      %b3 = air.channel.put async @channel_B_l3[%c3_0, %c0_0] (%arg16[%c0_0, %offset_b] [%c64, %c64] [%c504, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
      %c_out = air.channel.get async @channel_C[%c0_0, %c0_0] (%arg17[%offset_a, %offset_b] [%c128, %c256] [%c504, %c1_0]) {id = 6 : i32} : (memref<*xf32>)

      air.segment @mm args(%seg_arg0=%arg9, %seg_arg1=%arg10) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %c8_s = arith.constant 8 : index
        %c64_s = arith.constant 64 : index
        %c128_s = arith.constant 128 : index
        %c256_s = arith.constant 256 : index

        %alloc_a = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b0 = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b1 = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b2 = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b3 = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<128x256xf32, 1 : i32>

        %ga = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a[] [] []) {id = 7 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb0 = air.channel.get async @channel_B_l3[%c0_s, %c0_s] (%alloc_b0[] [] []) {id = 8 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb1 = air.channel.get async @channel_B_l3[%c1_s, %c0_s] (%alloc_b1[] [] []) {id = 9 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb2 = air.channel.get async @channel_B_l3[%c2_s, %c0_s] (%alloc_b2[] [] []) {id = 10 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb3 = air.channel.get async @channel_B_l3[%c3_s, %c0_s] (%alloc_b3[] [] []) {id = 11 : i32} : (memref<64x64xbf16, 1 : i32>)

        %pa = air.channel.put async [%ga] @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 12 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pb0 = air.channel.put async [%gb0] @channel_B_l2l1_0[] (%alloc_b0[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 13 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pb1 = air.channel.put async [%gb1] @channel_B_l2l1_1[] (%alloc_b1[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pb2 = air.channel.put async [%gb2] @channel_B_l2l1_2[] (%alloc_b2[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 15 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pb3 = air.channel.put async [%gb3] @channel_B_l2l1_3[] (%alloc_b3[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 16 : i32} : (memref<64x64xbf16, 1 : i32>)

        %pc = air.channel.put async @channel_C[%c0_s, %c0_s] (%alloc_c[%c0_s, %c0_s] [%c128_s, %c256_s] [%c256_s, %c1_s]) {id = 17 : i32} : (memref<128x256xf32, 1 : i32>)

        memref.dealloc %alloc_a : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_b0 : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_b1 : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_b2 : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_b3 : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_c : memref<128x256xf32, 1 : i32>
      }
    }
    return
  }
}

// The N-boundary partition: the last B chunk is received as 64 rows of 56
// columns, and sent to the cores as 7 blocks of 8 columns over all 64 K rows,
// padded by one block; the full chunks and A are left as they are.
// CHECK-LABEL: air.segment @mm_n_boundary
// CHECK: air.channel.get{{.*}}@channel_B_l3_n_boundary[%{{.*}}, %{{.*}}] (%{{.*}}[%{{.*}}, %{{.*}}] [%{{.*}}, %c56] [%{{.*}}, %{{.*}}])
// CHECK: air.channel.put{{.*}}@channel_A_l2l1_n_boundary[] ({{.*}}) {id = {{[0-9]+}} : i32} : (memref<64x64xbf16, 1 : i32>)
// CHECK: air.channel.put{{.*}}@channel_B_l2l1_0_n_boundary[] ({{.*}}) {id = {{[0-9]+}} : i32} : (memref<64x64xbf16, 1 : i32>)
// CHECK: air.channel.put{{.*}}@channel_B_l2l1_3_n_boundary[] (%{{.*}}[%{{.*}}, %{{.*}}, %{{.*}}] [7, %c64{{.*}}, %c8{{.*}}] [%c8{{.*}}, %c64{{.*}}, %c1{{.*}}]) {{{.*}}pad_after = array<i32: 1, 0, 0>
