//===- air_specialize_channel_broadcast_core_stream.mlir -------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-specialize-dma-broadcast | FileCheck %s

// An npu_core_stream channel broadcast down two columns. The split channels
// keep the pinned core port, and the herd's stream end is dispatched like a
// get, each branch yielding the stream handle the kernel takes.

// CHECK: [[$SET0:#set[0-9]*]] = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 3 >= 0)>
// CHECK: air.channel @w_0 [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream", core_port = 1 : i64}
// CHECK: air.channel @w_1 [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream", core_port = 1 : i64}
// CHECK-LABEL: func.func @core_stream_broadcast
// CHECK: air.channel.put {{.*}}@w_0
// CHECK: air.channel.put {{.*}}@w_1
// CHECK: air.herd
// CHECK: %[[S:[0-9]+]] = affine.if [[$SET0]]()
// CHECK:   %[[S0:.*]] = air.channel.stream_get @w_0[
// CHECK:   affine.yield %[[S0]] : !air.stream
// CHECK: } else {
// CHECK:   %[[S1:.*]] = air.channel.stream_get @w_1[
// CHECK:   affine.yield %[[S1]] : !air.stream
// CHECK: }
// CHECK: func.call @kernel(%[[S]])
// CHECK-NOT: @w[
air.channel @w [2, 1] {broadcast_shape = [2, 4], channel_type = "npu_core_stream", core_port = 1}
func.func private @kernel(!air.stream)
func.func @core_stream_broadcast() {
  %c1 = arith.constant 1 : index
  air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %buf = memref.alloc() : memref<64xi32, 1>
      air.channel.put @w[%c0, %c0] (%buf[] [] []) : (memref<64xi32, 1>)
      air.channel.put @w[%c1_s, %c0] (%buf[] [] []) : (memref<64xi32, 1>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c4) {
        %s = air.channel.stream_get @w[%tx, %ty] : !air.stream
        func.call @kernel(%s) : (!air.stream) -> ()
      }
      memref.dealloc %buf : memref<64xi32, 1>
    }
  }
  return
}
