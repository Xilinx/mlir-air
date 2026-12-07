//===- shim_dma_channel_pin_fallback.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu1_2col' | FileCheck %s

// A broadcast flow has no shim tile of its own in its bucket, and the fallback
// that reuses the sparsest existing one must not pick a tile whose pinned
// channel is taken: @bc then gets a shim tile of its own and keeps channel 0,
// rather than going to channel 1 next to @a.

// CHECK-DAG: aie.shim_dma_allocation @air_a({{.*}}, MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_bc({{.*}}, MM2S, 0)

module {
  air.channel @a [1, 1] {air.shim_dma_channel = 0 : i32}
  air.channel @bc [1, 1] {air.shim_dma_channel = 0 : i32, broadcast_shape = [2, 1]}
  air.channel @to_core [1, 1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    air.channel.put @a[] (%arg0[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.channel.put @bc[] (%arg1[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @a[] (%l2_0[] [] []) {id = 4 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c2_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.get @bc[%tx, %ty] (%buf[] [] []) {id = 8 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
      memref.dealloc %l2_0 : memref<64xi32, 1>
    }
    return
  }
}
