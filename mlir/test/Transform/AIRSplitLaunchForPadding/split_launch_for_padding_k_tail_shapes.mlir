//===- split_launch_for_padding_k_tail_shapes.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding --split-input-file | FileCheck %s

// Gets of a boundary L2 tile filled in part, as K tails make them, are cut to
// the rows the cut put still sends (M = 300: 44 rows of A's last tile;
// N = 200: 8 columns of B's).

// A K step of one element: a put of 64 x 1. Its unit dimension still lines
// up with the buffer's.
// CHECK-LABEL: func.func @k_one
// CHECK: air.segment @mm_m_boundary
// CHECK: air.channel.get {{.*}}@channel_A_l3_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c44{{[_0-9]*}}, %c1{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])

module {
  air.channel @channel_A_l3 [1, 1]
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_A_l2l1 [1, 1]
  air.channel @channel_C [1, 1]
  func.func @k_one(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    air.launch (%x, %y, %z) in (%sx=%c5, %sy=%c4, %sz=%c1) args(%a=%arg0, %b=%arg1, %c=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 300, 200, 1>, air.tile_sizes = array<i64: 64, 64>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32_0 = arith.constant 32 : index
      %c64_0 = arith.constant 64 : index
      %c100_0 = arith.constant 100 : index
      %c200_0 = arith.constant 200 : index
      %offset_a = arith.muli %x, %c64_0 : index
      %offset_b = arith.muli %y, %c64_0 : index
      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c0_0] [%c64_0, %c1_0] [%c1_0, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[] (%b[%c0_0, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      
      %cg = air.channel.get async @channel_C[] (%c[%offset_a, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 7 : i32} : (memref<*xf32>)
      air.segment @mm args(%sx0=%x, %sy0=%y) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4_s = arith.constant 4 : index
        %c8_s = arith.constant 8 : index
        %c32_s = arith.constant 32 : index
        %c64_s = arith.constant 64 : index
        %c512_s = arith.constant 512 : index
        %c1024_s = arith.constant 1024 : index
        %c2048_s = arith.constant 2048 : index
        %alloc_a = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<64x64xf32, 1 : i32>
        %ga0 = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a[%c0_s, %c0_s] [%c64_s, %c1_s] [%c64_s, %c1_s]) {id = 8 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb0 = air.channel.get async @channel_B_l3[] (%alloc_b[] [] []) {id = 11 : i32} : (memref<64x64xbf16, 1 : i32>)
        
        %pa0 = air.channel.put async @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pc = air.channel.put async @channel_C[] (%alloc_c[] [] []) {id = 17 : i32} : (memref<64x64xf32, 1 : i32>)
      }
    }
    return
  }
}

// -----

// B's buffer has leading unit dimensions, and its get of the K tail is one
// dimension with no offsets: 32 rows of 64.
// CHECK-LABEL: func.func @unit_dims
// CHECK: air.segment @mm_n_boundary
// CHECK: air.channel.get {{.*}}@channel_B_l3_n_boundary[] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c32{{[_0-9]*}}, %c8{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])

module {
  air.channel @channel_A_l3 [1, 1]
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_A_l2l1 [1, 1]
  air.channel @channel_C [1, 1]
  func.func @unit_dims(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    air.launch (%x, %y, %z) in (%sx=%c5, %sy=%c4, %sz=%c1) args(%a=%arg0, %b=%arg1, %c=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 300, 200, 1>, air.tile_sizes = array<i64: 64, 64>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32_0 = arith.constant 32 : index
      %c64_0 = arith.constant 64 : index
      %c100_0 = arith.constant 100 : index
      %c200_0 = arith.constant 200 : index
      %offset_a = arith.muli %x, %c64_0 : index
      %offset_b = arith.muli %y, %c64_0 : index
      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c0_0] [%c64_0, %c64_0] [%c100_0, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[] (%b[%c0_0, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      %b1 = air.channel.put async [%b0] @channel_B_l3[] (%b[%c64_0, %offset_b] [%c32_0, %c64_0] [%c200_0, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
      %cg = air.channel.get async @channel_C[] (%c[%offset_a, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 7 : i32} : (memref<*xf32>)
      air.segment @mm args(%sx0=%x, %sy0=%y) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4_s = arith.constant 4 : index
        %c8_s = arith.constant 8 : index
        %c32_s = arith.constant 32 : index
        %c64_s = arith.constant 64 : index
        %c512_s = arith.constant 512 : index
        %c1024_s = arith.constant 1024 : index
        %c2048_s = arith.constant 2048 : index
        %alloc_a = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b = memref.alloc() : memref<1x1x64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<64x64xf32, 1 : i32>
        %ga0 = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a[] [] []) {id = 8 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb0 = air.channel.get async @channel_B_l3[] (%alloc_b[] [] []) {id = 11 : i32} : (memref<1x1x64x64xbf16, 1 : i32>)
        %gb1 = air.channel.get async [%gb0] @channel_B_l3[] (%alloc_b[] [%c2048_s] [%c1_s]) {id = 12 : i32} : (memref<1x1x64x64xbf16, 1 : i32>)
        %pa0 = air.channel.put async @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pc = air.channel.put async @channel_C[] (%alloc_c[] [] []) {id = 17 : i32} : (memref<64x64xf32, 1 : i32>)
      }
    }
    return
  }
}

// -----

// A's get walks the rows in blocks of 8: the blocks and their rows are merged
// so that the get ends at row 44, inside a block.
// CHECK-LABEL: func.func @blocked
// CHECK: air.segment @mm_m_boundary
// CHECK: air.channel.get {{.*}}@channel_A_l3_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] [%c44{{[_0-9]*}}, %c32{{[_0-9]*}}] [%c64{{[_0-9]*}}, %c1{{[_0-9]*}}])

module {
  air.channel @channel_A_l3 [1, 1]
  air.channel @channel_B_l3 [1, 1]
  air.channel @channel_A_l2l1 [1, 1]
  air.channel @channel_C [1, 1]
  func.func @blocked(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xf32>) {
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c1 = arith.constant 1 : index
    air.launch (%x, %y, %z) in (%sx=%c5, %sy=%c4, %sz=%c1) args(%a=%arg0, %b=%arg1, %c=%arg2) : memref<*xbf16>, memref<*xbf16>, memref<*xf32> attributes {air.actual_sizes = array<i64: 300, 200, 1>, air.tile_sizes = array<i64: 64, 64>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32_0 = arith.constant 32 : index
      %c64_0 = arith.constant 64 : index
      %c100_0 = arith.constant 100 : index
      %c200_0 = arith.constant 200 : index
      %offset_a = arith.muli %x, %c64_0 : index
      %offset_b = arith.muli %y, %c64_0 : index
      %a0 = air.channel.put async @channel_A_l3[%c0_0, %c0_0] (%a[%offset_a, %c0_0] [%c64_0, %c32_0] [%c100_0, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
      %b0 = air.channel.put async @channel_B_l3[] (%b[%c0_0, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
      
      %cg = air.channel.get async @channel_C[] (%c[%offset_a, %offset_b] [%c64_0, %c64_0] [%c200_0, %c1_0]) {id = 7 : i32} : (memref<*xf32>)
      air.segment @mm args(%sx0=%x, %sy0=%y) : index, index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4_s = arith.constant 4 : index
        %c8_s = arith.constant 8 : index
        %c32_s = arith.constant 32 : index
        %c64_s = arith.constant 64 : index
        %c512_s = arith.constant 512 : index
        %c1024_s = arith.constant 1024 : index
        %c2048_s = arith.constant 2048 : index
        %alloc_a = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_b = memref.alloc() : memref<64x64xbf16, 1 : i32>
        %alloc_c = memref.alloc() : memref<64x64xf32, 1 : i32>
        %ga0 = air.channel.get async @channel_A_l3[%c0_s, %c0_s] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c8_s, %c32_s] [%c512_s, %c64_s, %c1_s]) {id = 8 : i32} : (memref<64x64xbf16, 1 : i32>)
        %gb0 = air.channel.get async @channel_B_l3[] (%alloc_b[] [] []) {id = 11 : i32} : (memref<64x64xbf16, 1 : i32>)
        
        %pa0 = air.channel.put async @channel_A_l2l1[] (%alloc_a[%c0_s, %c0_s, %c0_s] [%c8_s, %c64_s, %c8_s] [%c8_s, %c64_s, %c1_s]) {id = 14 : i32} : (memref<64x64xbf16, 1 : i32>)
        %pc = air.channel.put async @channel_C[] (%alloc_c[] [] []) {id = 17 : i32} : (memref<64x64xf32, 1 : i32>)
      }
    }
    return
  }
}
