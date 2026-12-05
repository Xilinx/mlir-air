//===- air_specialize_channel_broadcast_3x4.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-specialize-dma-broadcast | FileCheck %s

// A channel broadcast along the y dimension of a 3 x 4 herd (one source per
// column, every row of that column). Each get's condition pins x and leaves y
// free over the herd's 4 rows, 0..3.

// CHECK-DAG: [[$SET0:#set[0-9]*]] = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 3 >= 0)>
// CHECK-DAG: [[$SET1:#set[0-9]*]] = affine_set<()[s0, s1] : (s0 - 1 == 0, s1 >= 0, -s1 + 3 >= 0)>
// CHECK-LABEL: func.func @bcast_3x4
// CHECK: air.herd
// CHECK: affine.if [[$SET0]]
// CHECK: air.channel.get{{.*}}@chB_0
// CHECK: } else {
// CHECK: affine.if [[$SET1]]
// CHECK: air.channel.get{{.*}}@chB_1
// CHECK: } else {
// CHECK: air.channel.get{{.*}}@chB_2

module {
  air.channel @chB [3, 1] {broadcast_shape = [3, 4]}
  func.func @bcast_3x4() {
    %c1 = arith.constant 1 : index
    air.launch (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      air.segment @seg {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %b0 = memref.alloc() : memref<64xi8, 1 : i32>
        %b1 = memref.alloc() : memref<64xi8, 1 : i32>
        %b2 = memref.alloc() : memref<64xi8, 1 : i32>
        air.channel.put @chB[%c0, %c0] (%b0[] [] []) : (memref<64xi8, 1 : i32>)
        air.channel.put @chB[%c1_s, %c0] (%b1[] [] []) : (memref<64xi8, 1 : i32>)
        air.channel.put @chB[%c2, %c0] (%b2[] [] []) : (memref<64xi8, 1 : i32>)
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c3, %sy=%c4) {
          %l1 = memref.alloc() : memref<64xi8, 2 : i32>
          air.channel.get @chB[%tx, %ty] (%l1[] [] []) : (memref<64xi8, 2 : i32>)
          memref.dealloc %l1 : memref<64xi8, 2 : i32>
        }
        memref.dealloc %b0 : memref<64xi8, 1 : i32>
        memref.dealloc %b1 : memref<64xi8, 1 : i32>
        memref.dealloc %b2 : memref<64xi8, 1 : i32>
      }
    }
    return
  }
}
