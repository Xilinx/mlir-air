//===- fuse_channels_core_stream.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1,L2,L3" | FileCheck %s

// Two npu_core_stream channels, each ending at a core stream port the kernel
// reads. Each is a port of its own, so they are not time-multiplexed onto one
// channel, however aggressive the mode.
// CHECK-LABEL: @two_core_streams
// CHECK: air.channel.put {{.*}}@chan_a
// CHECK: air.channel.put {{.*}}@chan_b
// CHECK: air.herd
// CHECK: air.channel.stream_get @chan_a
// CHECK: air.channel.stream_get @chan_b
module {
  air.channel @chan_a [1, 1] {channel_type = "npu_core_stream", core_port = 0}
  air.channel @chan_b [1, 1] {channel_type = "npu_core_stream", core_port = 1}
  func.func private @kernel(!air.stream, !air.stream)
  func.func @two_core_streams() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
          %x = memref.alloc() : memref<32xi32, 1>
          air.execute_terminator %x : memref<32xi32, 1>
        }
        %tb2, %l2b = air.execute -> (memref<32xi32, 1>) {
          %x = memref.alloc() : memref<32xi32, 1>
          air.execute_terminator %x : memref<32xi32, 1>
        }
        %pa = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %ta2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chan_a[] (%l2a[] [] []) : (memref<32xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %pb = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %tb2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chan_b[] (%l2b[] [] []) : (memref<32xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %a = air.channel.stream_get @chan_a[%tx, %ty] : !air.stream
          %b = air.channel.stream_get @chan_b[%tx, %ty] : !air.stream
          %e = air.execute {
            func.call @kernel(%a, %b) : (!air.stream, !air.stream) -> ()
          }
        }
      }
    }
    return
  }
}
