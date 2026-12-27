//===- writes_only_in_loop.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -air-dma-to-channel | FileCheck %s

// A herd writes two parts of one L3 buffer in every trip of a loop, and never
// reads it (tiles of a GEMM's output, each from its own channel). There is no
// read to keep in step with: on the host side each get keeps a loop of its
// own. In one loop they would take turns, each waiting for the other's tile,
// while the cores make them in their own order.

// CHECK-LABEL: func.func @two_writes_in_loop
// CHECK: scf.for
// CHECK: air.channel.get async {{.*}}@[[A:channel_[0-9]+]]
// CHECK-NOT: air.channel.get
// CHECK: scf.yield
// CHECK: scf.for
// CHECK: air.channel.get async {{.*}}@[[B:channel_[0-9]+]]
// CHECK-NOT: air.channel.get
// CHECK: scf.yield
// CHECK: air.segment

func.func @two_writes_in_loop(%c: memref<128xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%sx = %c1) args(%lc = %c) : memref<128xi32> {
    air.segment @seg args(%sc = %lc) : memref<128xi32> {
      %c1_0 = arith.constant 1 : index
      air.herd @herd tile (%tx, %ty) in (%nx = %c1_0, %ny = %c1_0) args(%hc = %sc) : memref<128xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32
        scf.for %k = %c0 to %c4 step %c1_1 {
          %off = arith.muli %k, %c32 : index
          %off2 = arith.addi %off, %c16 : index
          %a = memref.alloc() : memref<16xi32, 2>
          %b = memref.alloc() : memref<16xi32, 2>
          linalg.fill ins(%one : i32) outs(%a : memref<16xi32, 2>)
          linalg.fill ins(%two : i32) outs(%b : memref<16xi32, 2>)
          air.dma_memcpy_nd (%hc[%off] [%c16] [%c1_1], %a[] [] []) : (memref<128xi32>, memref<16xi32, 2>)
          air.dma_memcpy_nd (%hc[%off2] [%c16] [%c1_1], %b[] [] []) : (memref<128xi32>, memref<16xi32, 2>)
          memref.dealloc %a : memref<16xi32, 2>
          memref.dealloc %b : memref<16xi32, 2>
        }
      }
    }
  }
  return
}
