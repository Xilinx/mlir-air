//===- split_launch_for_padding_split_l2.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s

// A's 64-row tile reaches L2 as four 16 x 64 buffers, one per shim channel
// (as air-split-l2-memref leaves it), each sent to L1 as [8, 16, 8] with
// strides [8, 64, 1]: dim 1 walks the buffer's rows (M), dims 0 and 2 its K.
// M=108, M_TILE=64 -> the last M-block has 44 rows: shims 0 and 1 are full,
// shim 2 has 12 rows (padded by 4), shim 3 none. N=64 is tile-aligned.
// The buffer's rows are what each shim's L3->L2 put cuts, so a full shim is
// not padded along K, whose extent (64) is the one that overlaps M=44.

module {
  air.channel @channel_A_l3 [4, 1]
  air.channel @channel_A_l2l1_0 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_1 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_2 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_A_l2l1_3 [1, 1] {broadcast_shape = [1, 4]}
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_C [1, 1]
  air.channel @a_l3 [2, 1]

  func.func @matmul_split_l2(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    air.launch (%arg9, %arg10, %arg11) in (%arg12=%c2, %arg13=%c1, %arg14=%c1) args(%arg15=%arg0, %arg16=%arg1, %arg17=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 108, 64, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c48 = arith.constant 48 : index
      %c64 = arith.constant 64 : index

      %offset_a = arith.muli %arg9, %c64 : index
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

  func.func @m_in_dim1(%a: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%i, %j, %k) in (%si=%c2, %sj=%c1, %sk=%c1) args(%aa=%a) : memref<*xbf16> attributes {air.actual_sizes = array<i64: 100, 0, 1>, air.tile_sizes = array<i64: 64, 1>} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %off = arith.muli %i, %c64 : index
      %off1 = arith.addi %off, %c32 : index
      %p1 = air.channel.put async @a_l3[%c1_0, %c0] (%aa[%c0, %off1] [%c16, %c32] [%c128, %c1_0]) : (memref<*xbf16>)
      %p0 = air.channel.put async @a_l3[%c0, %c0] (%aa[%c0, %off] [%c16, %c32] [%c128, %c1_0]) : (memref<*xbf16>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %b0 = memref.alloc() : memref<16x32xbf16, 1 : i32>
        %b1 = memref.alloc() : memref<16x32xbf16, 1 : i32>
        %g0 = air.channel.get async @a_l3[%c0_s, %c0_s] (%b0[] [] []) : (memref<16x32xbf16, 1 : i32>)
        %g1 = air.channel.get async @a_l3[%c1_s, %c0_s] (%b1[] [] []) : (memref<16x32xbf16, 1 : i32>)
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @matmul_split_l2
// M-boundary L3->L2: shims 0 and 1 keep 16 rows, shim 2 reads 12. Shim 3,
// past the matrix, reads the tile's first 16 rows, as shim 0 does, instead
// of 16 rows past the end of A.
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[FIRST:[0-9]+]], {{.*}}] [%c16{{[_0-9]*}}, %c64
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] {{.*}} [%c16{{[_0-9]*}}, %c64
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] {{.*}} [12, %c64
// CHECK: channel.put {{.*}} @channel_A_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[FIRST]], {{.*}}] [%c16{{[_0-9]*}}, %c64
// Shim 2's L2 buffer takes the 12 rows; the others are written whole.
// CHECK: channel.get {{.*}} @channel_A_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[] [] [])
// CHECK: channel.get {{.*}} @channel_A_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[] [] [])
// CHECK: channel.get {{.*}} @channel_A_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c12{{[_0-9]*}}, %c64{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1
// CHECK: channel.get {{.*}} @channel_A_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[] [] [])
// L2->L1: only shim 2's rows (dim 1) are padded; no K padding anywhere.
// CHECK-NOT: pad_after
// CHECK: @channel_A_l2l1_0_m_boundary[] {{.*}} [%c8{{[_0-9]*}}, %c16{{[_0-9]*}}, %c8{{[_0-9]*}}] {{.*}} {id = 12 : i32}
// CHECK-NOT: pad_after
// CHECK: @channel_A_l2l1_1_m_boundary[] {{.*}} [%c8{{[_0-9]*}}, %c16{{[_0-9]*}}, %c8{{[_0-9]*}}] {{.*}} {id = 13 : i32}
// CHECK: @channel_A_l2l1_2_m_boundary[] {{.*}} [%c8{{[_0-9]*}}, 12, %c8{{[_0-9]*}}] {{.*}} pad_after = array<i32: 0, 4, 0>
// CHECK: @channel_A_l2l1_3_m_boundary[] {{.*}} {id = 15 : i32}

// A's M runs along its pattern's dimension 1, and its part 1 (offset
// tile + 32) is put before part 0 (the tile's offset itself): the padded
// dimension is the one part 0 shows. Of the last tile's 36 columns, part 1
// gets 4.
// CHECK-LABEL: func.func @m_in_dim1
// CHECK: channel.put {{.*}} @a_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] {{.*}} [%c16{{[_0-9]*}}, 4]
// CHECK: channel.put {{.*}} @a_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] {{.*}} [%c16{{[_0-9]*}}, %c32
// CHECK: channel.get {{.*}} @a_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c16{{[_0-9]*}}, %c4
