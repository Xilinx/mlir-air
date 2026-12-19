//===- memtile_drain_only.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=3 col-offset=2 device=xcve2802" | FileCheck %s

// A memtile whose only buffer is filled and never read out still needs a DMA
// program: the core sending into it stalls on the stream otherwise. Here the
// core's output goes to an L2 buffer with no channel.put, as happens to an
// output block that lies past the problem bounds once
// air-split-launch-for-padding has removed its write-back.

// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.use_lock(%[[DRAIN:.*]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<32xi32, 1>
// CHECK-NEXT: aie.use_lock(%[[DRAIN]], Release, %{{.*}})

module {
  air.channel @from_core [1, 1]
  func.func @func_drain_only() {
    air.segment @seg0 {
      %c1 = arith.constant 1 : index
      %l2_drain = memref.alloc() : memref<32xi32, 1>
      air.channel.get @from_core[] (%l2_drain[] [] []) {id = 1 : i32} : (memref<32xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<32xi32, 2>
        air.channel.put @from_core[%tx, %ty] (%buf[] [] []) {id = 2 : i32} : (memref<32xi32, 2>)
        memref.dealloc %buf : memref<32xi32, 2>
      }
      memref.dealloc %l2_drain : memref<32xi32, 1>
    }
    return
  }
}
