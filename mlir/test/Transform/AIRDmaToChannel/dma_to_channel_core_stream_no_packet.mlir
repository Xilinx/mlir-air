//===- dma_to_channel_core_stream_no_packet.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel="shim-dma-channels-per-col=1" 2>/dev/null | FileCheck %s

// An L3 -> core stream channel loads the shim like any input channel, but its
// core end is a stream port, so it is never turned into a packet flow; with
// two inputs on a column of one shim channel, the plain DMA channel beside it
// is.
// CHECK: air.channel @cs [1, 1] {channel_type = "npu_core_stream"}
// CHECK: air.channel @dma [1, 1] {channel_type = "npu_dma_packet"}
module {
  air.channel @cs [1, 1] {channel_type = "npu_core_stream"}
  air.channel @dma [1, 1]
  func.func private @kernel(!air.stream, memref<64xi32, 2>)
  func.func @f(%a: memref<64xi32>, %b: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%x=%a, %y=%b) : memref<64xi32>, memref<64xi32> {
      %c0 = arith.constant 0 : index
      air.channel.put @cs[%c0, %c0] (%x[] [] []) : (memref<64xi32>)
      air.channel.put @dma[%c0, %c0] (%y[] [] []) : (memref<64xi32>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %buf = memref.alloc() : memref<64xi32, 2>
          %s = air.channel.stream_get @cs[%tx, %ty] : !air.stream
          air.channel.get @dma[%tx, %ty] (%buf[] [] []) : (memref<64xi32, 2>)
          func.call @kernel(%s, %buf) : (!air.stream, memref<64xi32, 2>) -> ()
          memref.dealloc %buf : memref<64xi32, 2>
        }
      }
    }
    return
  }
}
