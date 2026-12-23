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

// -----

// A bundle of two broadcast down two columns: each stream end takes the
// bundle element its column names and keeps its row as the destination of
// that element's broadcast. One memtile channel feeds each column.

// CHECK-LABEL: aie.device
// CHECK-DAG: aie.flow(%[[MEM:.*]], DMA : [[A:[0-9]+]], %tile_0_2, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[A]], %tile_0_3, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[A]], %tile_0_4, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[A]], %tile_0_5, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[B:[0-9]+]], %tile_1_2, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[B]], %tile_1_3, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[B]], %tile_1_4, Core : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[B]], %tile_1_5, Core : 0)

module {
  air.channel @in [1]
  air.channel @w [2, 1] {broadcast_shape = [2, 4], channel_type = "npu_core_stream"}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %b = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b[] [] []) : (memref<1024xi32, 1>)
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        air.channel.put @w[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @w[%i1, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        %h2 = arith.constant 2 : index
        %h4 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h2, %sy = %h4) {
          %l = memref.alloc() : memref<64xi32, 2>
          %v = air.channel.stream_get @w[%tx, %ty] : !air.stream
          func.call @kernel(%l, %v) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// One channel's handle taken twice on a core: both calls get the one port the
// channel holds there, and there is one flow.

// CHECK-LABEL: aie.device
// CHECK: %[[P:.*]] = arith.constant 0 : i32
// CHECK: func.call @k(%[[P]]) : (i32) -> ()
// CHECK: func.call @k(%[[P]]) : (i32) -> ()
// CHECK: aie.flow(%{{.*}}, DMA : {{[0-9]+}}, %tile_0_2, Core : 0)
// CHECK-NOT: aie.flow(

module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream", core_port = 0}
  func.func private @k(!air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      air.channel.put @a[%c0, %c0] (%arg[%c0] [%c512] [%c1]) : (memref<1024xi32>)
      air.channel.put @a[%c0, %c0] (%arg[%c512] [%c512] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %s0 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          func.call @k(%s0) : (!air.stream) -> ()
          %s1 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          func.call @k(%s1) : (!air.stream) -> ()
        }
      }
    }
    return
  }
}

// -----

// A function with a body hands the stream handle on to the kernel: both take
// the port number as an i32.

// CHECK-LABEL: aie.device
// CHECK: func.call @wrap(%{{.*}}, %{{.*}}) : (memref<64xi32>, i32) -> ()
// CHECK: func.func private @wrap(%{{.*}}: memref<64xi32>, %[[P:.*]]: i32)
// CHECK-NEXT: call @consume(%{{.*}}, %[[P]]) : (memref<64xi32>, i32) -> ()
// CHECK: func.func private @consume(memref<64xi32>, i32)

module {
  air.channel @x [1, 1] {channel_type = "npu_core_stream"}
  func.func private @consume(memref<64xi32, 2>, !air.stream)
  func.func @wrap(%l: memref<64xi32, 2>, %s: !air.stream) {
    func.call @consume(%l, %s) : (memref<64xi32, 2>, !air.stream) -> ()
    return
  }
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
          func.call @wrap(%l, %i) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
      }
    }
    return
  }
}
