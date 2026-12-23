//===- air_channel_core_stream.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s | FileCheck %s

// The herd-side ends of npu_core_stream channels are stream handles passed to
// the kernel; the other ends are ordinary puts and gets on L2.

// CHECK: air.channel @w [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream", core_port = 1 : i64}
// CHECK: func.func private @kernel(memref<32xi32, 2>, !air.stream, !air.stream)
// CHECK: %[[W:.*]] = air.channel.stream_get @w[%{{.*}}, %{{.*}}] : !air.stream
// CHECK: %[[O:.*]] = air.channel.stream_put @o[%{{.*}}, %{{.*}}] : !air.stream
// CHECK: func.call @kernel(%{{.*}}, %[[W]], %[[O]])
air.channel @w [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream", core_port = 1}
air.channel @o [1, 4] {channel_type = "npu_core_stream"}
func.func private @kernel(memref<32xi32, 2>, !air.stream, !air.stream)
func.func @core_stream(%arg0: memref<1024xi32>) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  air.launch (%x, %y) in (%sx = %c1, %sy = %c1) {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c4_0 = arith.constant 4 : index
      %buf = memref.alloc() : memref<1024xi32, 1>
      air.channel.put @w[%c0, %c0] (%buf[] [] []) : (memref<1024xi32, 1>)
      air.channel.get @o[%c0, %c0] (%buf[] [] []) : (memref<1024xi32, 1>)
      air.herd @h tile (%tx, %ty) in (%hx = %c1_0, %hy = %c4_0) {
        %a = memref.alloc() : memref<32xi32, 2>
        %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
        %o = air.channel.stream_put @o[%tx, %ty] : !air.stream
        func.call @kernel(%a, %w, %o) : (memref<32xi32, 2>, !air.stream, !air.stream) -> ()
        memref.dealloc %a : memref<32xi32, 2>
      }
      memref.dealloc %buf : memref<1024xi32, 1>
    }
  }
  return
}
