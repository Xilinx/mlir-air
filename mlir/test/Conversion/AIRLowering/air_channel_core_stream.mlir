//===- air_channel_core_stream.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std | FileCheck %s

// L3 puts and gets whose herd ends are core stream ports: each shim transfer
// takes the id of the stream end it feeds or drains, as it would a get's or
// put's.
// CHECK-LABEL: func.func @core_stream
// CHECK: airrt.dma_memcpy_nd(%c3_i32, {{.*}}) {chan_name = @in}
// CHECK: airrt.dma_memcpy_nd(%c4_i32, {{.*}}) {chan_name = @out}
module {
  air.channel @in [1, 1] {channel_type = "npu_core_stream"}
  air.channel @out [1, 1] {channel_type = "npu_core_stream"}
  func.func private @kernel(!air.stream, !air.stream)
  func.func @core_stream(%a0: memref<64xi32>, %a1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%x=%a0, %y=%a1) : memref<64xi32>, memref<64xi32> {
      %c0 = arith.constant 0 : index
      %0 = air.channel.put async @in[%c0, %c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %1 = air.channel.get async @out[%c0, %c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      air.segment @segment_0 {
        %c1_s = arith.constant 1 : index
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %i = air.channel.stream_get @in[%tx, %ty] {id = 3 : i32} : !air.stream
          %o = air.channel.stream_put @out[%tx, %ty] {id = 4 : i32} : !air.stream
          func.call @kernel(%i, %o) : (!air.stream, !air.stream) -> ()
        }
      }
    }
    return
  }
}
