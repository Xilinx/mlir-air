//===- air_channel_core_stream_ends.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu2" | FileCheck %s
// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s

// A core's output stream port drains into a memtile buffer: the flow leaves
// the core's Core bundle, and the kernel gets the port number.

// CHECK-LABEL: aie.device
// CHECK: %[[T:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[T]])
// CHECK: %[[P:.*]] = arith.constant 0 : i32
// CHECK: func.call @produce(%{{.*}}, %[[P]]) : (memref<64xi32, 2>, i32) -> ()
// CHECK: func.func private @produce(memref<64xi32, 2>, i32)
// CHECK: aie.flow(%[[T]], Core : 0, %{{.*}}, DMA : {{[0-9]+}})
// CHECK-NOT: aie.mem(%[[T]])

module {
  air.channel @out [1, 1] {channel_type = "npu_core_stream"}
  air.channel @back [1]
  func.func private @produce(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.segment @seg {
        %b = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        %i0 = arith.constant 0 : index
        air.channel.get @out[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @back[] (%b[] [] []) : (memref<1024xi32, 1>)
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %l = memref.alloc() : memref<64xi32, 2>
          %o = air.channel.stream_put @out[%tx, %ty] : !air.stream
          func.call @produce(%l, %o) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b : memref<1024xi32, 1>
      }
      air.channel.get @back[] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
    }
    return
  }
}

// -----

// DDR straight into a core's input stream port: the shim allocation names the
// channel, and its flow ends at the core's Core bundle.

// CHECK-LABEL: aie.device
// CHECK: %[[T:.*]] = aie.tile(0, 2)
// CHECK: func.call @consume(%{{.*}}, %{{.*}}) : (memref<64xi32, 2>, i32) -> ()
// CHECK: aie.flow(%[[SHIM:.*]], DMA : [[CH:[0-9]+]], %[[T]], Core : 0)
// CHECK: aie.shim_dma_allocation @air_x(%[[SHIM]], MM2S, [[CH]])
// CHECK-NOT: aie.mem(%[[T]])

module {
  air.channel @x [1, 1] {channel_type = "npu_core_stream"}
  func.func private @consume(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @x[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %l = memref.alloc() : memref<64xi32, 2>
          %i = air.channel.stream_get @x[%tx, %ty] : !air.stream
          func.call @consume(%l, %i) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
      }
    }
    return
  }
}
