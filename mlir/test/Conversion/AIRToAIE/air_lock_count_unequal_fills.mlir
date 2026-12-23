//===- air_lock_count_unequal_fills.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="device=npu2 row-offset=2 col-offset=0 emit-herd-lock=true" | FileCheck %s

// An L2 buffer filled three times per run, each fill read a different number
// of times before the next: 1, 3, 2 (a staggered GEMM's held operand, whose
// first and last loads serve part of a column group each). One counted lock
// pair for the buffer would let a fill wait for the rounded average of reads
// (2): the first fill's single read would leave the second fill waiting, and
// the second fill's three reads would let the third overwrite the buffer one
// read early. Each fill is a descriptor of its own: it waits for the previous
// fill's reads and allows its own, and the write lock starts at the last
// fill's reads.

// CHECK-LABEL: aie.device
// CHECK: %[[EMPTY:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 2 : i32}
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0
// CHECK: aie.use_lock(%[[FULL:.*]], AcquireGreaterEqual, %c1_i32)
// CHECK: aie.use_lock(%[[EMPTY]], Release, %c1_i32)
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %c2_i32)
// CHECK: aie.use_lock(%[[FULL]], Release, %c1_i32)
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %c1_i32)
// CHECK: aie.use_lock(%[[FULL]], Release, %c3_i32)
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %c3_i32)
// CHECK: aie.use_lock(%[[FULL]], Release, %c2_i32)

module {
  air.channel @in [1, 1]
  air.channel @toCore [1, 1]
  func.func @fills(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<192xi32> {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c1_1 = arith.constant 1 : index
      air.channel.put @in[] (%a[%c0] [%c64] [%c1_1]) : (memref<192xi32>)
      air.channel.put @in[] (%a[%c64] [%c64] [%c1_1]) : (memref<192xi32>)
      air.channel.put @in[] (%a[%c128] [%c64] [%c1_1]) : (memref<192xi32>)
      air.segment @seg {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %l2 = memref.alloc() : memref<64xi32, 1>
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %i = %c0_0 to %c3 step %c1_0 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %i = %c0_0 to %c2 step %c1_0 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c6 = arith.constant 6 : index
          %buf = memref.alloc() : memref<64xi32, 2>
          scf.for %j = %c0_h to %c6 step %c1_h {
            air.channel.get @toCore[%x, %y] (%buf[] [] []) : (memref<64xi32, 2>)
          }
          memref.dealloc %buf : memref<64xi32, 2>
        }
        memref.dealloc %l2 : memref<64xi32, 1>
      }
    }
    return
  }
}

// -----

// The same fills with the second one read by an affine.for: the walk that
// counts each fill's reads does not model that loop, so it gives up and the
// buffer keeps a single fill BD.

// CHECK-LABEL: aie.device
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.dma_bd
// CHECK-NOT: aie.dma_bd
// CHECK: aie.shim_dma_allocation

module {
  air.channel @in [1, 1]
  air.channel @toCore [1, 1]
  func.func @fills(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<192xi32> {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c1_1 = arith.constant 1 : index
      air.channel.put @in[] (%a[%c0] [%c64] [%c1_1]) : (memref<192xi32>)
      air.channel.put @in[] (%a[%c64] [%c64] [%c1_1]) : (memref<192xi32>)
      air.channel.put @in[] (%a[%c128] [%c64] [%c1_1]) : (memref<192xi32>)
      air.segment @seg {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %l2 = memref.alloc() : memref<64xi32, 1>
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        affine.for %i = 0 to 3 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %i = %c0_0 to %c2 step %c1_0 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c6 = arith.constant 6 : index
          %buf = memref.alloc() : memref<64xi32, 2>
          scf.for %j = %c0_h to %c6 step %c1_h {
            air.channel.get @toCore[%x, %y] (%buf[] [] []) : (memref<64xi32, 2>)
          }
          memref.dealloc %buf : memref<64xi32, 2>
        }
        memref.dealloc %l2 : memref<64xi32, 1>
      }
    }
    return
  }
}
