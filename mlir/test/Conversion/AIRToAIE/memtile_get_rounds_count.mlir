//===- memtile_get_rounds_count.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=3 col-offset=2 device=xcve2802" | sed 's/air.refeed_count = 3 : i32, //' > %t.counted
// RUN: sed 's/air.refeed_count = 3 : i32, //' %s | air-opt -air-to-aie="row-offset=3 col-offset=2 device=xcve2802" > %t.plain
// RUN: diff %t.counted %t.plain
// RUN: FileCheck %s < %t.counted

// An L2 get receiving 3 rounds into one buffer, as air-opt-memtile-dma-bds
// leaves a loop of gets the induction variable does not reach: the get keeps
// the count as its air.refeed_count. The memtile's descriptor repeats for
// every round that arrives, so the lowering is the same with the count or
// without it.

// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.dma_bd(%{{.*}} : memref<32xi32, 1>

module {
  air.channel @from_core [1, 1]
  func.func @three_rounds() {
    air.segment @seg0 {
      %c1 = arith.constant 1 : index
      %l2 = memref.alloc() : memref<32xi32, 1>
      air.channel.get @from_core[] (%l2[] [] []) {air.refeed_count = 3 : i32, id = 1 : i32} : (memref<32xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {sym_name = "herd0"} {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %buf = memref.alloc() : memref<32xi32, 2>
        scf.for %i = %c0 to %c3 step %c1_0 {
          air.channel.put @from_core[%tx, %ty] (%buf[] [] []) {id = 2 : i32} : (memref<32xi32, 2>)
        }
        memref.dealloc %buf : memref<32xi32, 2>
      }
      memref.dealloc %l2 : memref<32xi32, 1>
    }
    return
  }
}
