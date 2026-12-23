//===- air_channel_core_stream_segment_unroll.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s

// A segment unrolled twice, each copy's core reading its own element of a
// core stream bundle that DDR feeds. Each device keeps the element its core
// reads and drops the other, whose only end left there is the DDR put.

// CHECK: aie.device(npu3_1col) @seg_0_0
// CHECK: func.call @k(%{{.*}}, %{{.*}}) : (memref<64xi32, 2>, i32) -> ()
// CHECK: air.channel @[[C0:.*]] [1, 1] {channel_type = "npu_core_stream"}
// CHECK-NOT: air.channel @
// CHECK: aie.flow(%{{.*}}, DMA : {{[0-9]+}}, %tile_0_2, Core : 0)
// CHECK: aie.device(npu3_1col) @seg_1_0
// CHECK: func.call @k(%{{.*}}, %{{.*}}) : (memref<64xi32, 2>, i32) -> ()
// CHECK: air.channel @{{.*}} [1, 1] {channel_type = "npu_core_stream"}
// CHECK-NOT: air.channel @
// CHECK: aie.flow(%{{.*}}, DMA : {{[0-9]+}}, %tile_0_2, Core : 0)

module {
  air.channel @x [2, 1] {channel_type = "npu_core_stream"}
  func.func private @k(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<2048xi32>) {
    %0 = air.launch async () in () args(%arg = %a) : memref<2048xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %p0 = air.channel.put async @x[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) {id = 4 : i32} : (memref<2048xi32>)
      %p1 = air.channel.put async @x[%c1, %c0] (%arg[%c1024] [%c1024] [%c1]) {id = 5 : i32} : (memref<2048xi32>)
      %c2 = arith.constant 2 : index
      %s = air.segment @seg async unroll(%ux, %uy) in (%sx=%c2, %sy=%c1) attributes {id = 2 : i32} {
        %c1s = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%hx=%c1s, %hy=%c1s) args(%u=%ux) : index attributes {id = 3 : i32} {
          %c0h = arith.constant 0 : index
          %t, %l = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %w = air.channel.stream_get @x[%u, %c0h] {id = 6 : i32} : !air.stream
          %t2 = air.execute [%t] {
            func.call @k(%l, %w) : (memref<64xi32, 2>, !air.stream) -> ()
          }
        }
      }
    }
    return
  }
}
