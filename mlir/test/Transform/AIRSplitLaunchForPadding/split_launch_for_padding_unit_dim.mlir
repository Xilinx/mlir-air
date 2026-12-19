//===- split_launch_for_padding_unit_dim.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s
// RUN: sed 's/, air.tile_sizes = array<i64: 64, 64>//' %s | not air-opt -air-split-launch-for-padding 2>&1 | FileCheck %s --check-prefix=INFER

// One row of A (M=1) in a 64-row tile: the launch has one step along M, so
// no offset multiplies its index and the M tile size is given
// (air.tile_sizes). A's tile reaches L2 as four 16 x 64 buffers, one per
// shim: shim 0 reads its one row and pads 15, shims 1 to 3 have none.

module {
  air.channel @channel_A_l3 [4, 1]
  air.channel @channel_A_l2l1_0 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_1 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_2 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_3 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_C [1, 1]

  func.func @matmul_unit_dim(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    air.launch (%arg9, %arg10, %arg11) in (%arg12=%c1, %arg13=%c2, %arg14=%c1) args(%arg15=%arg0, %arg16=%arg1, %arg17=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 1, 0, 1>, air.tile_sizes = array<i64: 64, 64>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c48 = arith.constant 48 : index
      %c64 = arith.constant 64 : index

      %offset_a = arith.constant 0 : index
      %offset_b = arith.muli %arg10, %c64 : index
      %row1 = arith.addi %offset_a, %c16 : index
      %row2 = arith.addi %offset_a, %c32 : index
      %row3 = arith.addi %offset_a, %c48 : index

      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%arg15[%offset_a, %c0_0] [%c16, %c64] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %a1 = air.channel.put async @channel_A_l3[%c1_0, %c0_0] (%arg15[%row1, %c0_0] [%c16, %c64] [%c64, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
      %a2 = air.channel.put async @channel_A_l3[%c2_0, %c0_0] (%arg15[%row2, %c0_0] [%c16, %c64] [%c64, %c1_0]) {id = 3 : i32} : (memref<*xbf16>)
      %a3 = air.channel.put async @channel_A_l3[%c3_0, %c0_0] (%arg15[%row3, %c0_0] [%c16, %c64] [%c64, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[%c0_0, %c0_0] (%arg16[%c0_0, %offset_b] [%c64, %c64] [%c64, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
      %c_out = air.channel.get async @channel_C[%c0_0, %c0_0] (%arg17[%offset_a, %offset_b] [%c64, %c64] [%c64, %c1_0]) {id = 6 : i32} : (memref<*xf32>)

      air.segment @mm args(%seg_arg0=%arg9, %seg_arg1=%arg10) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %c8_s = arith.constant 8 : index
        %c16_s = arith.constant 16 : index
        %c64_s = arith.constant 64 : index

        %alloc_a0 = memref.alloc() : memref<16x64xbf16, 1 : i32>
        %alloc_a1 = memref.alloc() : memref<16x64xbf16, 1 : i32>
        %alloc_a2 = memref.alloc() : memref<16x64xbf16, 1 : i32>
        %alloc_a3 = memref.alloc() : memref<16x64xbf16, 1 : i32>
        %alloc_b = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<64x64xf32, 1 : i32>

        %ga0 = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a0[] [] []) {id = 7 : i32} : (memref<16x64xbf16, 1 : i32>)
        %ga1 = air.channel.get async @channel_A_l3[%c1_s, %c0_s] (%alloc_a1[] [] []) {id = 8 : i32} : (memref<16x64xbf16, 1 : i32>)
        %ga2 = air.channel.get async @channel_A_l3[%c2_s, %c0_s] (%alloc_a2[] [] []) {id = 9 : i32} : (memref<16x64xbf16, 1 : i32>)
        %ga3 = air.channel.get async @channel_A_l3[%c3_s, %c0_s] (%alloc_a3[] [] []) {id = 10 : i32} : (memref<16x64xbf16, 1 : i32>)
        %gb = air.channel.get async @channel_B_l3[%c0_s, %c0_s] (%alloc_b[] [] []) {id = 11 : i32} : (memref<64x64xbf16, 1 : i32>)

        %pa0 = air.channel.put async [%ga0] @channel_A_l2l1_0[] (%alloc_a0[%c0_s, %c0_s, %c0_s] [%c8_s, %c16_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 12 : i32} : (memref<16x64xbf16, 1 : i32>)
        %pa1 = air.channel.put async [%ga1] @channel_A_l2l1_1[] (%alloc_a1[%c0_s, %c0_s, %c0_s] [%c8_s, %c16_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 13 : i32} : (memref<16x64xbf16, 1 : i32>)
        %pa2 = air.channel.put async [%ga2] @channel_A_l2l1_2[] (%alloc_a2[%c0_s, %c0_s, %c0_s] [%c8_s, %c16_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<16x64xbf16, 1 : i32>)
        %pa3 = air.channel.put async [%ga3] @channel_A_l2l1_3[] (%alloc_a3[%c0_s, %c0_s, %c0_s] [%c8_s, %c16_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 15 : i32} : (memref<16x64xbf16, 1 : i32>)

        %pc = air.channel.put async @channel_C[%c0_s, %c0_s] (%alloc_c[%c0_s, %c0_s] [%c64_s, %c64_s] [%c64_s, %c1_s]) {id = 16 : i32} : (memref<64x64xf32, 1 : i32>)

        memref.dealloc %alloc_a0 : memref<16x64xbf16, 1 : i32>
        memref.dealloc %alloc_a1 : memref<16x64xbf16, 1 : i32>
        memref.dealloc %alloc_a2 : memref<16x64xbf16, 1 : i32>
        memref.dealloc %alloc_a3 : memref<16x64xbf16, 1 : i32>
        memref.dealloc %alloc_b : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_c : memref<64x64xf32, 1 : i32>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @matmul_unit_dim
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[ROW0:c0[_0-9]*]], {{.*}} [1, %c64
// Shims 1 to 3 hold no row of A: they read shim 0's row instead of rows 16 to
// 63, which are past A's end.
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[ROW0]], {{.*}} [1, %c64
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[ROW0]], {{.*}} [1, %c64
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[ROW0]], {{.*}} [1, %c64
// CHECK: channel.get {{.*}} @channel_A_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c1{{[_0-9]*}}, %c64{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1
// CHECK: @channel_A_l2l1_0_m_boundary[] {{.*}} [%c8{{[_0-9]*}}, 1, %c8{{[_0-9]*}}] {{.*}} pad_after = array<i32: 0, 15, 0>

// INFER: could not infer tile sizes from launch body offset computations
