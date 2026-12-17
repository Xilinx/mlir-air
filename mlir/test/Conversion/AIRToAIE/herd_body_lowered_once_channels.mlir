//===- herd_body_lowered_once_channels.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="device=npu2 row-offset=2 col-offset=0" 2>&1 | FileCheck %s

// The herd body is lowered once before the cores are cloned from it, but its
// channels' wrap-and-stride lists are canonicalized in each core, where the
// tile index is a constant: the outer offset, a quotient of the tile index,
// is then 0 in both cores, and each core's DMA reads 8 elements from 4.
// CHECK-NOT: error
// CHECK-LABEL: aie.device(npu2)
// CHECK-DAG: aie.dma_bd(%buf1 : memref<2x16xi32, 2> offset = 4 len = 8)
// CHECK-DAG: aie.dma_bd(%buf0 : memref<2x16xi32, 2> offset = 4 len = 8)

air.channel @chan [2, 1]
func.func @f() {
  %c1 = arith.constant 1 : index
  air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) {
    air.segment @seg {
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      air.herd @herd tile (%tx, %ty) in (%sx=%c2_0, %sy=%c1_0) {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c4 = arith.constant 4 : index
        %c8 = arith.constant 8 : index
        %c16 = arith.constant 16 : index
        %buf = memref.alloc() : memref<2x16xi32, 2>
        %o = arith.divui %tx, %c2 : index
        air.channel.get @chan[%tx, %ty] (%buf[%o, %c4] [%c1_1, %c8] [%c16, %c1_1]) : (memref<2x16xi32, 2>)
        memref.dealloc %buf : memref<2x16xi32, 2>
      }
    }
  }
  return
}
