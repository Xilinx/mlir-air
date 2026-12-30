//===- air_herd_to_aie_mem_bank_objectfifo.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -verify-diagnostics -air-place-herds='num-rows=2 num-cols=2 row-anchor=3 col-anchor=5' --air-to-aie='use-objectfifo=true device=xcve2802'

// With use-objectfifo, the objectfifo allocates the channel's buffers, so a
// bank requested on the alloc it replaces is refused rather than dropped.

module {
  air.channel @channel_0 [1, 1]
  func.func @pinned(%arg0: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%arg5=%arg0) : memref<32xi32> {
      air.channel.put @channel_0[] (%arg5[] [] []) : (memref<32xi32>)
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @herd_0 tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          // expected-error @+1 {{which use-objectfifo cannot honour}}
          %buf = memref.alloc() {aie.mem_bank = 1 : i32} : memref<32xi32, 2>
          air.channel.get @channel_0[] (%buf[] [] []) : (memref<32xi32, 2>)
          memref.dealloc %buf : memref<32xi32, 2>
        }
      }
    }
    return
  }
}
