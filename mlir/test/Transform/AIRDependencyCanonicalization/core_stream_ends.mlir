//===- core_stream_ends.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -air-dependency-canonicalize | FileCheck %s

// npu_core_stream channels: the herd's ends are core stream ports
// (air.channel.stream_get / stream_put), the others DMA puts and gets. The
// far ends pair with the stream ends and become async as for any channel.
// A stream end moves no data in the IR: it stays a plain op in the herd, with
// no token and no air.execute around it.

// CHECK-LABEL: func.func @f
// CHECK: air.segment @seg async
// CHECK: air.channel.put async {{.*}}@in[
// CHECK: air.herd @herd_0
// CHECK-NEXT: air.channel.stream_get @in[
// CHECK-NEXT: air.channel.stream_put @out[
// CHECK: air.channel.get async {{.*}}@out[
module {
  air.channel @in [1, 1] {channel_type = "npu_core_stream"}
  air.channel @out [1, 1] {channel_type = "npu_core_stream"}
  func.func private @kernel(!air.stream, !air.stream)
  func.func @f(%b: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%y=%b) : memref<64xi32> {
      %c0 = arith.constant 0 : index
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %l2 = memref.alloc() : memref<64xi32, 1>
        air.channel.put @in[%c0_s, %c0_s] (%l2[] [] []) : (memref<64xi32, 1>)
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %i = air.channel.stream_get @in[%tx, %ty] : !air.stream
          %o = air.channel.stream_put @out[%tx, %ty] : !air.stream
          func.call @kernel(%i, %o) : (!air.stream, !air.stream) -> ()
        }
        memref.dealloc %l2 : memref<64xi32, 1>
      }
      air.channel.get @out[%c0, %c0] (%y[] [] []) : (memref<64xi32>)
    }
    return
  }
}
