//===- split_launch_for_padding_core_stream.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s

// The cloned boundary launch renames its channels, the herd's core stream
// end (air.channel.stream_get) with them. M=200 with tileM=128 leaves a
// boundary along M only.

// CHECK-LABEL: func.func @core_stream_boundary
// CHECK: air.channel.put {{.*}}@cs_interior[
// CHECK: air.channel.stream_get @cs_interior[
// CHECK: air.channel.put {{.*}}@cs_m_boundary[
// CHECK: air.channel.stream_get @cs_m_boundary[
// CHECK-NOT: @cs[

module {
  air.channel @cs [2, 1] {channel_type = "npu_core_stream"}
  func.func private @kernel(!air.stream)

  func.func @core_stream_boundary(%arg0: memref<256x256xf32>) {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    air.launch (%arg3, %arg4) in (%arg5=%c2, %arg6=%c1) args(%arg7=%arg0) : memref<256x256xf32> attributes {air.actual_sizes = array<i64: 200, 128, 1>} {
      %c0_0 = arith.constant 0 : index
      %c128 = arith.constant 128 : index
      %offset_m = arith.muli %arg3, %c128 : index
      %offset_n = arith.muli %arg4, %c128 : index
      %t0 = air.channel.put async @cs[%arg3, %c0_0] (%arg7[%offset_m, %offset_n] [%c128, %c128] [%c128, %c0_0]) {id = 1 : i32} : (memref<256x256xf32>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %s = air.channel.stream_get @cs[%tx, %ty] : !air.stream
          func.call @kernel(%s) : (!air.stream) -> ()
        }
      }
    }
    return
  }
}
