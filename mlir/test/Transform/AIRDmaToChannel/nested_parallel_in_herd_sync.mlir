//===- nested_parallel_in_herd_sync.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel | FileCheck %s

// A parallel loop in a herd's body around a DMA runs in order, as a nest of
// scf.fors, on the core and on the host: the DMAs of its iterations become
// transfers on one channel, which pair in order. The host's loop takes the
// herd's shape, the channel's.

// CHECK: air.channel @[[C:.*]] [2, 1]
// CHECK-LABEL: func.func @sync_parallel
// CHECK: scf.parallel (%[[X:.*]], %[[Y:.*]]) = ({{.*}}) to (%c2{{.*}}, %c1{{.*}})
// CHECK: scf.for
// CHECK: scf.for
// CHECK: air.channel.put @[[C]][%[[X]], %[[Y]]]
// CHECK: air.herd
// CHECK-NOT: scf.parallel
// CHECK: scf.for
// CHECK: scf.for
// CHECK: air.channel.get @[[C]]

func.func @sync_parallel(%a: memref<256xi32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  air.herd tile (%tx, %ty) in (%nx = %c2, %ny = %c1) args(%h = %a) : memref<256xi32> {
    %c0 = arith.constant 0 : index
    %c1_0 = arith.constant 1 : index
    %c2_0 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %buf = memref.alloc() : memref<16xi32, 2>
    scf.parallel (%i, %j) = (%c0, %c0) to (%c2_0, %c2_0) step (%c1_0, %c1_0) {
      %t = arith.muli %tx, %c64 : index
      %ii = arith.muli %i, %c16 : index
      %o1 = arith.addi %t, %ii : index
      %jj = arith.muli %j, %c32 : index
      %off = arith.addi %o1, %jj : index
      air.dma_memcpy_nd (%buf[] [] [], %h[%off] [%c16] [%c1_0]) : (memref<16xi32, 2>, memref<256xi32>)
      scf.reduce
    }
    memref.dealloc %buf : memref<16xi32, 2>
  }
  return
}
