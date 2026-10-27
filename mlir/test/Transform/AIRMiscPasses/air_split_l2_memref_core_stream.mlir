//===- air_split_l2_memref_core_stream.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// An L2 buffer feeding two cores' stream ports (npu_core_stream). The herd's
// ends name those ports, so the buffer and its channel are left whole rather
// than split onto new channels the stream ends would not follow.
// CHECK-LABEL: func.func @core_stream_not_split
// CHECK: memref.alloc() : memref<5120xbf16, 1 : i32>
// CHECK: air.channel.put {{.*}}@aL2ToL1[
// CHECK: air.channel.put {{.*}}@aL2ToL1[
// CHECK: air.channel.stream_get @aL2ToL1[
// CHECK-NOT: memref<2560xbf16, 1 : i32>

air.channel @inA [1]
air.channel @aL2ToL1 [1, 2] {channel_type = "npu_core_stream"}
func.func private @kernel(!air.stream)
func.func @core_stream_not_split(%arg0: memref<5120xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg2) in (%arg3=%c1) args(%arg4=%arg0) : memref<5120xbf16> attributes {id = 1 : i32} {
    %1 = air.segment @segment_0 async {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %async_token, %results = air.execute -> (memref<5120xbf16, 1 : i32>) {
        %alloc = memref.alloc() : memref<5120xbf16, 1 : i32>
        air.execute_terminator %alloc : memref<5120xbf16, 1 : i32>
      }
      %2 = air.channel.get async [%async_token]  @inA[%c0] (%results[] [] []) {id = 1 : i32} : (memref<5120xbf16, 1 : i32>)
      %3 = air.channel.put async [%2]  @aL2ToL1[%c0, %c0] (%results[0] [2560] [1]) {id = 2 : i32} : (memref<5120xbf16, 1 : i32>)
      %4 = air.channel.put async [%2]  @aL2ToL1[%c0, %c1_0] (%results[2560] [2560] [1]) {id = 3 : i32} : (memref<5120xbf16, 1 : i32>)
      %async_token_0 = air.execute [%3, %4] {
        memref.dealloc %results : memref<5120xbf16, 1 : i32>
      }
      %10 = air.herd @herd_a async tile (%arg6, %arg7) in (%arg8=%c1_0, %arg9=%c2) attributes {id = 2 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %s = air.channel.stream_get @aL2ToL1[%arg6, %arg7] : !air.stream
        %e = air.execute {
          func.call @kernel(%s) : (!air.stream) -> ()
        }
      }
    }
  }
  return
}
