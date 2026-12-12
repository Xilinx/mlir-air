//===- fuse_channels_two_l3_buffers.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels | FileCheck %s

// A core sends two results from one L1 buffer, one after the other, to two
// L3 buffers at the same offsets (a row's mean and its rstd). The channels
// stay apart: fusing them would keep one L3 get, looped twice, and write the
// first buffer twice and the second never.

// CHECK-LABEL: func.func @two_results
// CHECK: air.launch
// CHECK-NOT: scf.for
// CHECK: air.channel.get{{.*}}@channel_0{{.*}}(%[[MEAN:[a-z0-9]+]]
// CHECK: air.channel.get{{.*}}@channel_1{{.*}}(%[[RSTD:[a-z0-9]+]]
// CHECK: air.herd
// CHECK: air.channel.put{{.*}}@channel_0
// CHECK: air.channel.put{{.*}}@channel_1

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  func.func @two_results(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%a4=%arg0, %a5=%arg1) : memref<16xf32>, memref<16xf32> {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.channel.get async @channel_0[%c0, %c0] (%a4[%c0] [%c16] [%c1_l]) {id = 1 : i32} : (memref<16xf32>)
      %2 = air.channel.get async @channel_1[%c0, %c0] (%a5[%c0] [%c16] [%c1_l]) {id = 2 : i32} : (memref<16xf32>)
      %3 = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %4 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %tb, %buf = air.execute -> (memref<16xf32, 2>) {
            %al = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %al : memref<16xf32, 2>
          }
          %5 = air.channel.put async [%tb] @channel_0[%x, %y] (%buf[] [] []) {id = 3 : i32} : (memref<16xf32, 2>)
          %6 = air.channel.put async [%5] @channel_1[%x, %y] (%buf[] [] []) {id = 4 : i32} : (memref<16xf32, 2>)
          %td = air.execute [%6] {
            memref.dealloc %buf : memref<16xf32, 2>
          }
        }
      }
    }
    return
  }
}
