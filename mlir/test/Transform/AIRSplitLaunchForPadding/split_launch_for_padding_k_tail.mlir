//===- split_launch_for_padding_k_tail.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s

// A matmul with K = 100: one 64-wide K step and a 36-wide tail. The tail is
// moved in two parts, each with its own get: 32 columns of A's L2 tile (32
// rows of B's), then a partial block of 4. With M = 300 and N = 200, 44 rows
// of A's last tile and 8 columns of B's lie inside the matrices.
//
// At the boundary each partial get is cut to match its put: A's to 44 rows,
// B's to 8 columns (the canonicalizer folded B's gets into one dimension).
// The L2->L1 put of the last block is already padded along K and is left
// alone; the other puts are padded along M.

// CHECK-LABEL: func.func @matmul_k_tail

// CHECK: air.segment @mm_m_boundary
// CHECK: air.channel.get {{.*}}@channel_A_l3_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c44{{[_0-9]*}}, %c64{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_A_l3_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c44{{[_0-9]*}}, %c32{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_A_l3_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c32{{[_0-9]*}}] [%c44{{[_0-9]*}}, %c4{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_B_l3_m_boundary[] (%{{.*}}[] [] [])
// CHECK: air.channel.get {{.*}}@channel_B_l3_m_boundary[] (%{{.*}}[%c0{{[_0-9]*}}] [%c2048{{[_0-9]*}}] [%c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_B_l3_m_boundary[] (%{{.*}}[%c2048{{[_0-9]*}}] [%c256{{[_0-9]*}}] [%c1{{[_0-9]*}}])
// CHECK: air.channel.put {{.*}}@channel_A_l2l1_m_boundary[] (%{{.*}}[{{.*}}] [%c8{{[_0-9]*}}, 44, %c8{{[_0-9]*}}] {{.*}} pad_after = array<i32: 0, 20, 0>
// CHECK: air.channel.put {{.*}}@channel_A_l2l1_m_boundary[] (%{{.*}}[{{.*}}] [%c4{{[_0-9]*}}, 44, %c8{{[_0-9]*}}] {{.*}} pad_after = array<i32: 0, 20, 0>
// CHECK: air.channel.put {{.*}}@channel_A_l2l1_m_boundary[] (%{{.*}}[%c0{{[_0-9]*}}, %c32{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c4{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}]) {id = 16 : i32, pad_after = array<i32: 0, 4>, pad_before = array<i32: 0, 0>}

// CHECK: air.segment @mm_n_boundary
// CHECK: air.channel.get {{.*}}@channel_A_l3_n_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c32{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_B_l3_n_boundary[] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c8{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_B_l3_n_boundary[] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c32{{[_0-9]*}}, %c8{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.channel.get {{.*}}@channel_B_l3_n_boundary[] (%{{.*}}[%c32{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c4{{[_0-9]*}}, %c8{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])

module {
  air.channel @channel_A_l3 [1, 1]
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_A_l2l1 [1, 1]
  air.channel @channel_C [1, 1]

  func.func @matmul_k_tail(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    air.launch (%x, %y, %z) in (%sx=%c5, %sy=%c4, %sz=%c1) args(%a=%arg0, %b=%arg1, %c=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 300, 200, 1>, air.tile_sizes = array<i64: 64, 64>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c4_0 = arith.constant 4 : index
      %c32_0 = arith.constant 32 : index
      %c64_0 = arith.constant 64 : index
      %c96_0 = arith.constant 96 : index
      %c100_0 = arith.constant 100 : index
      %c200_0 = arith.constant 200 : index
      %offset_a = arith.muli %x, %c64_0 : index
      %offset_b = arith.muli %y, %c64_0 : index
      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c0_0] [%c64_0, %c64_0] [%c100_0, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %a1 = air.channel.put async [%a0] @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c64_0] [%c64_0, %c32_0] [%c100_0, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
      %a2 = air.channel.put async [%a1] @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c96_0] [%c64_0, %c4_0] [%c100_0, %c1_0]) {id = 3 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[] (%b[%c0_0, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      %b1 = air.channel.put async [%b0] @channel_B_l3[] (%b[%c64_0, %offset_b] [%c32_0, %c64_0] [%c200_0, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
      %b2 = air.channel.put async [%b1] @channel_B_l3[] (%b[%c96_0, %offset_b] [%c4_0, %c64_0] [%c200_0, %c1_0]) {id = 6 : i32} : (memref<*xbf16>)
      %cg = air.channel.get async @channel_C[] (%c[%offset_a, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 7 : i32} : (memref<*xf32>)

      air.segment @mm args(%sx0=%x, %sy0=%y) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4_s = arith.constant 4 : index
        %c8_s = arith.constant 8 : index
        %c32_s = arith.constant 32 : index
        %c64_s = arith.constant 64 : index
        %c256_s = arith.constant 256 : index
        %c2048_s = arith.constant 2048 : index
        %alloc_a = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<64x64xf32, 1 : i32>
        %ga0 = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a[] [] []) {id = 8 : i32} : (memref<64x64xbf16, 1 : i32>)
        %ga1 = air.channel.get async [%ga0] @channel_A_l3[%c0_s, %c0_s] (%alloc_a[%c0_s, %c0_s] [%c64_s, %c32_s] [%c64_s, %c1_s]) {id = 9 : i32} : (memref<64x64xbf16, 1 : i32>)
        %ga2 = air.channel.get async [%ga1] @channel_A_l3[%c0_s, %c0_s] (%alloc_a[%c0_s, %c32_s] [%c64_s, %c4_s] [%c64_s, %c1_s]) {id = 10 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb0 = air.channel.get async @channel_B_l3[] (%alloc_b[] [] []) {id = 11 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb1 = air.channel.get async [%gb0] @channel_B_l3[] (%alloc_b[%c0_s] [%c2048_s] [%c1_s]) {id = 12 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb2 = air.channel.get async [%gb1] @channel_B_l3[] (%alloc_b[%c2048_s] [%c256_s] [%c1_s]) {id = 13 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pa0 = air.channel.put async [%ga0] @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pa1 = air.channel.put async [%ga1, %pa0] @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c4_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 15 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pa2 = air.channel.put async [%ga2, %pa1] @channel_A_l2l1[] (%alloc_a[%c0_s, %c32_s] [%c64_s, %c4_s] [%c64_s, %c1_s]) {id = 16 : i32, pad_after = array<i32: 0, 4>, pad_before = array<i32: 0, 0>} : (memref<64x64xbf16, 1 : i32>)
        %pc = air.channel.put async @channel_C[] (%alloc_c[] [] []) {id = 17 : i32} : (memref<64x64xf32, 1 : i32>)
        memref.dealloc %alloc_a : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_b : memref<64x64xbf16, 1 : i32>
        memref.dealloc %alloc_c : memref<64x64xf32, 1 : i32>
      }
    }
    return
  }
}
