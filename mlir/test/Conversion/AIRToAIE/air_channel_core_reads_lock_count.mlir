//===- air_channel_core_reads_lock_count.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu2' | FileCheck %s

// The core reads the buffer a get fills twice. It takes and gives one token
// around its accesses, so the S2MM that refills the buffer moves one token
// too: counting the core's loads made it wait for two from a lock that starts
// at one and is given back one at a time, which never fills the buffer.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: %[[EMPTY:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 1 : i32}
// CHECK-NEXT: %[[FULL:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32}
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd
// CHECK-NEXT: aie.use_lock(%[[FULL]], Release, %c1_i32)
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %c1_i32)
// CHECK: affine.load
// CHECK: affine.load
// CHECK: aie.use_lock(%[[EMPTY]], Release, %c1_i32)

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0, %b=%arg1) : memref<64xi32>, memref<64xi32> {
      air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %buf = memref.alloc() : memref<64xi32, 2>
          %obuf = memref.alloc() : memref<64xi32, 2>
          air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          %v0 = affine.load %buf[0] : memref<64xi32, 2>
          %v1 = affine.load %buf[1] : memref<64xi32, 2>
          %s = arith.addi %v0, %v1 : i32
          affine.store %s, %obuf[0] : memref<64xi32, 2>
          air.channel.put @out[] (%obuf[] [] []) : (memref<64xi32, 2>)
          memref.dealloc %buf : memref<64xi32, 2>
          memref.dealloc %obuf : memref<64xi32, 2>
        }
      }
      air.channel.get @out[] (%b[] [] []) : (memref<64xi32>)
    }
    return
  }
}
