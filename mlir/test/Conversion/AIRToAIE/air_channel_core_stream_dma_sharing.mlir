//===- air_channel_core_stream_dma_sharing.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -verify-diagnostics -air-to-aie="row-offset=2 col-offset=0 device=npu2"

// One memtile buffer sent to eight cores' stream ports, one channel each.
// The memtile has fewer MM2S channels than that, so two flows land on one
// channel; a circuit-switched source would send both flows' data to both
// cores, which is reported instead of lowered.

module {
  air.channel @in [1]
  // expected-error @+2 {{streams to different destinations for two circuit-switched flows}}
  // expected-note @+1 {{the other flow}}
  air.channel @v [2, 4] {channel_type = "npu_core_stream"}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %b = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b[] [] []) : (memref<1024xi32, 1>)
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %i3 = arith.constant 3 : index
        air.channel.put @v[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i1] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i2] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i0, %i3] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i1, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i1, %i1] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i1, %i2] (%b[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @v[%i1, %i3] (%b[] [] []) : (memref<1024xi32, 1>)
        %h2 = arith.constant 2 : index
        %h4 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h2, %sy = %h4) {
          %l = memref.alloc() : memref<64xi32, 2>
          %v = air.channel.stream_get @v[%tx, %ty] : !air.stream
          func.call @kernel(%l, %v) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b : memref<1024xi32, 1>
      }
    }
    return
  }
}
