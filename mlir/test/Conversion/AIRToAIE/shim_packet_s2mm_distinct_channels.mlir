//===- shim_packet_s2mm_distinct_channels.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu2' | FileCheck %s

// Two independent L1 producers drain through the same shim tile. Although
// packetized MM2S flows may share a shim channel because each BD supplies a
// packet ID, S2MM flows must remain distinct: producer arrival order need not
// match the order of host destination BDs.

// The shim tile is left unplaced here on purpose -- the column is derived by
// air-to-aie, not pinned, so the CHECK binds the tile by SSA value and asserts
// only that both allocations share it on different S2MM channels.

// CHECK: %[[SHIM:.*]] = aie.logical_tile<ShimNOCTile>
// CHECK-DAG: aie.shim_dma_allocation @air_out0(%[[SHIM]], S2MM, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_out1(%[[SHIM]], S2MM, 1)

module {
  air.channel @out0 [] {channel_type = "npu_dma_packet"}
  air.channel @out1 [] {channel_type = "npu_dma_packet"}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    air.segment @seg {
      %c1 = arith.constant 1 : index
      air.herd @h0 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out0[] (%buf[] [] []) {id = 1 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
      air.herd @h1 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out1[] (%buf[] [] []) {id = 2 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
    }
    air.channel.get @out0[] (%arg0[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.channel.get @out1[] (%arg1[] [] []) {id = 4 : i32} : (memref<64xi32>)
    return
  }
}
