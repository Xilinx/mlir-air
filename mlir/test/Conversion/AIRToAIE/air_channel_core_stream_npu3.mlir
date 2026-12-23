//===- air_channel_core_stream_npu3.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s

// Two npu_core_stream channels from one memtile into the cores' stream ports:
// @w broadcast down the column on the port its core_port pins, @v one per core
// on the next free port. The kernel gets the port numbers; the cores get no
// buffer descriptor, lock or buffer for either.

// CHECK-LABEL: aie.device(npu3)
// CHECK: %[[T2:.*]] = aie.tile(0, 2)
// CHECK-NOT: xi8, 2
// CHECK: aie.core(%[[T2]])
// CHECK-DAG: %[[V:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[W:.*]] = arith.constant 1 : i32
// CHECK: func.call @kernel(%{{.*}}, %[[W]], %[[V]]) : (memref<64xi32, 2>, i32, i32) -> ()
// CHECK: func.func private @kernel(memref<64xi32, 2>, i32, i32)
// CHECK-DAG: aie.flow(%[[MEM:.*]], DMA : [[WCH:[0-9]+]], %[[T2]], Core : 1)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : [[WCH]], %{{.*}}, Core : 1)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : {{[0-9]+}}, %[[T2]], Core : 0)
// CHECK-NOT: aie.mem(%[[T2]])
// The host-side herd keeps its stream handles.
// CHECK: air.channel.stream_get @w

module {
  air.channel @in [1]
  air.channel @w [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream", core_port = 1}
  air.channel @v [1, 4] {channel_type = "npu_core_stream"}
  func.func private @kernel(memref<64xi32, 2>, !air.stream, !air.stream)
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
        %i2 = arith.constant 2 : index
        %i3 = arith.constant 3 : index
        air.channel.put @w[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i1] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i2] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i3] (%b[] [] []) : (memref<1024xi32, 1>)
        %h1 = arith.constant 1 : index
        %h4 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h4) {
          %l = memref.alloc() : memref<64xi32, 2>
          %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
          %v = air.channel.stream_get @v[%tx, %ty] : !air.stream
          func.call @kernel(%l, %w, %v) : (memref<64xi32, 2>, !air.stream, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b : memref<1024xi32, 1>
      }
    }
    return
  }
}
