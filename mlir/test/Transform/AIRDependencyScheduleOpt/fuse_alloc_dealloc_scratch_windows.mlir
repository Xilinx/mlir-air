//===- fuse_alloc_dealloc_scratch_windows.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-alloc-dealloc --split-input-file | FileCheck %s

// Scratch buffers allocated outside a herd, each of which every core fills
// before reading it. A copy per core behaves as the shared buffer only if each
// core's stretches from its writes to its reads can run without the other
// cores in between. Each stretch on its own holds a send or a receive, not
// both; where stretches overlap, their sends and receives count together.

// Tile 0 fills x, sends, fills y, reads x, receives, reads y; tile 1 the same
// with x and y swapped. x's stretch holds the send, y's the receive, and the
// two overlap: tile 1 may read y after tile 0 wrote it, so both stay shared.

// CHECK-LABEL: func.func @crossing_windows
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @crossing_windows() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        } else {
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// x's stretch holds the send and y's the receive, but x is read before y is
// written: the stretches do not overlap, so each core gets its own copies.

// CHECK-LABEL: func.func @separate_windows
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @separate_windows() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// x's stretch holds the send and overlaps y's, which overlaps z's, which holds
// the receive: x's and z's do not overlap, but they count together through
// y's, so all three stay shared.

// CHECK-LABEL: func.func @chained_windows
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{8|4|2}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c [1, 1]
  func.func @chained_windows() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      %z = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y, %bz=%z) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32>, memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<3xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%bz : memref<2xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %d = memref.load %bz[%k0] : memref<2xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
        memref.store %d, %o[%k2] : memref<3xi32, 2 : i32>
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
      memref.dealloc %z : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// As @separate_windows, with y allocated and passed to the herd first, so
// that the pass checks y, whose stretch comes later, before x.

// CHECK-LABEL: func.func @separate_windows_later_first
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @separate_windows_later_first() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%by=%y, %bx=%x) : memref<4xi32, 2 : i32>, memref<8xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      }
      memref.dealloc %y : memref<4xi32, 2 : i32>
      memref.dealloc %x : memref<8xi32, 2 : i32>
    }
    return
  }
}

// -----

// x is written in two loops with the send between them, and the read needs
// only the first: x's stretch starts at the first loop, so it holds the send
// and overlaps y's, which holds the receive. Both stay shared.

// CHECK-LABEL: func.func @stretch_from_first_write
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{2|4}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c [1, 1]
  func.func @stretch_from_first_write() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<2xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<2xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<3xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %k2 = arith.constant 2 : index
        scf.for %i = %k0 to %k1 step %k1 {
          memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
        }
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        scf.for %i = %k1 to %k2 step %k1 {
          memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
        }
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<2xi32, 2 : i32>
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
      }
      memref.dealloc %x : memref<2xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// x and z are read by a later herd, so they stay shared. y's stretch, which
// holds the receive, lies between x's and z's, which hold sends, and overlaps
// neither: y gets a copy per core.

// CHECK-LABEL: func.func @windows_before_and_after
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @g

module {
  air.channel @c [1, 1]
  func.func @windows_before_and_after() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      %z = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y, %bz=%z) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32>, memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<3xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%bz : memref<2xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %d = memref.load %bz[%k0] : memref<2xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
        memref.store %d, %o[%k2] : memref<3xi32, 2 : i32>
      }
      air.herd @g tile (%gx, %gy) in (%gsx=%c2, %gsy=%c1) args(%gbx=%x, %gbz=%z) : memref<8xi32, 2 : i32>, memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %a = memref.load %gbx[%k0] : memref<8xi32, 2 : i32>
        %d = memref.load %gbz[%k0] : memref<2xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %d, %o[%k1] : memref<2xi32, 2 : i32>
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
      memref.dealloc %z : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// One buffer filled twice, and no other buffer: the first stretch holds the
// send, the second the receive. They do not overlap, so x gets a copy per
// core.

// CHECK-LABEL: func.func @one_buffer_two_windows
// CHECK-NOT: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @one_buffer_two_windows() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x) : memref<8xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
    }
    return
  }
}

// -----

// x's and y's stretches overlap but together hold only sends, so each core
// gets its own copies.

// CHECK-LABEL: func.func @overlapping_windows_send_only
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @overlapping_windows_send_only() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// A matmul's operands: c's read is the put that sends it out, and the gets of
// a and b in the loop lie in c's stretch. The put is not in it, so the
// stretches together hold only receives and each core gets its own copies.

// CHECK-LABEL: func.func @matmul_operands
// CHECK: air.herd @h
// CHECK-COUNT-3: memref.alloc() : memref<4x4xi32, 2 : i32>
// CHECK: linalg.matmul

module {
  air.channel @A [2, 1]
  air.channel @B [2, 1]
  air.channel @C [2, 1]
  func.func @matmul_operands() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %a = memref.alloc() : memref<4x4xi32, 2 : i32>
      %b = memref.alloc() : memref<4x4xi32, 2 : i32>
      %c = memref.alloc() : memref<4x4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%ba=%a, %bb=%b, %bc=%c) : memref<4x4xi32, 2 : i32>, memref<4x4xi32, 2 : i32>, memref<4x4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k4 = arith.constant 4 : index
        %z = arith.constant 0 : i32
        linalg.fill ins(%z : i32) outs(%bc : memref<4x4xi32, 2 : i32>)
        scf.for %k = %k0 to %k4 step %k1 {
          air.channel.get @A[%tx, %ty] (%ba[] [] []) : (memref<4x4xi32, 2 : i32>)
          air.channel.get @B[%tx, %ty] (%bb[] [] []) : (memref<4x4xi32, 2 : i32>)
          linalg.matmul ins(%ba, %bb : memref<4x4xi32, 2 : i32>, memref<4x4xi32, 2 : i32>) outs(%bc : memref<4x4xi32, 2 : i32>)
        }
        air.channel.put @C[%tx, %ty] (%bc[] [] []) : (memref<4x4xi32, 2 : i32>)
      }
      memref.dealloc %a : memref<4x4xi32, 2 : i32>
      memref.dealloc %b : memref<4x4xi32, 2 : i32>
      memref.dealloc %c : memref<4x4xi32, 2 : i32>
    }
    return
  }
}

// -----

// x has two stretches, the first holding the send and the second the receive.
// y is sent out after the herd, so it stays shared; its stretch overlaps only
// x's first. Each set of overlapping stretches is judged on its own, so x
// gets a copy per core.

// CHECK-LABEL: func.func @windows_judged_per_set
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  air.channel @out [1, 1]
  func.func @windows_judged_per_set() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<3xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        %d = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
        memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
        memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
        memref.store %d, %o[%k2] : memref<3xi32, 2 : i32>
      }
      air.channel.put @out[] (%y[] [] []) : (memref<4xi32, 2 : i32>)
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// @crossing_windows with x and y as the two halves of one buffer: its two
// stretches overlap, so it stays shared.

// CHECK-LABEL: func.func @crossing_windows_one_buffer
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @crossing_windows_one_buffer() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x) : memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<3xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          scf.for %i = %k0 to %k1 step %k1 {
            memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
          }
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          scf.for %i = %k1 to %k2 step %k1 {
            memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
          }
          %a = memref.load %bx[%k0] : memref<2xi32, 2 : i32>
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k1] : memref<2xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
        } else {
          scf.for %i = %k1 to %k2 step %k1 {
            memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
          }
          air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          scf.for %i = %k0 to %k1 step %k1 {
            memref.store %v, %bx[%i] : memref<2xi32, 2 : i32>
          }
          %a = memref.load %bx[%k1] : memref<2xi32, 2 : i32>
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<2xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<3xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<3xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// x's read and y's are in one scf.if, with a send between them; the receive
// is in y's stretch before it. The send counts toward x's stretch, which
// overlaps y's, so both stay shared.

// CHECK-LABEL: func.func @send_in_op_holding_read
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c [1, 1]
  func.func @send_in_op_holding_read() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        scf.if %first {
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// @crossing_windows with x sent out after the herd, so x stays shared. Its
// stretches still cross y's, so y stays shared too.

// CHECK-LABEL: func.func @crossing_shared_partner
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  air.channel @out [1, 1]
  func.func @crossing_shared_partner() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        } else {
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      air.channel.put @out[] (%x[] [] []) : (memref<8xi32, 2 : i32>)
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// @crossing_windows with x marked air.shrinkage: it is already a copy per
// core, so its stretches do not count and y gets a copy per core.

// CHECK-LABEL: func.func @crossing_shrunk_partner
// CHECK: air.herd @h
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: linalg.fill

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @crossing_shrunk_partner() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() {air.shrinkage = true} : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        } else {
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// @separate_windows in a loop: each iteration runs x's stretch and then y's,
// so they still do not overlap and each core gets its own copies.

// CHECK-LABEL: func.func @separate_windows_in_loop
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @separate_windows_in_loop() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %k4 = arith.constant 4 : index
        scf.for %i = %k0 to %k4 step %k1 {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// Tile 0 sends in x's stretch, tile 1 receives in y's, each in its own branch
// of one scf.if. A core runs one branch, so the stretches in different
// branches do not overlap and each core gets its own copies.

// CHECK-LABEL: func.func @windows_in_branches
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c0 [1, 1]
  func.func @windows_in_branches() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %b, %o[%k0] : memref<2xi32, 2 : i32>
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          %b2 = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %b2, %o[%k0] : memref<2xi32, 2 : i32>
        } else {
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          %a2 = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a2, %o[%k0] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// @crossing_windows where tile 0 then sends, receives and reads y again: y
// is not scratch, as that read may see another core's fill. Its other
// stretches still cross x's, so x stays shared too.

// CHECK-LABEL: func.func @crossing_partner_not_scratch
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @crossing_partner_not_scratch() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<2xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        scf.if %first {
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.put @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          air.channel.get @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b2 = memref.load %by[%k1] : memref<4xi32, 2 : i32>
          memref.store %b2, %o[%k1] : memref<2xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        } else {
          linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
          air.channel.put @c1[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
          %a = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          air.channel.get @c0[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<2xi32, 2 : i32>
          memref.store %b, %o[%k1] : memref<2xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// Both buffers are filled before an scf.if; tile 0 sends and reads x, tile 1
// receives and reads y. A core runs one branch, so no core runs both
// stretches and each core gets its own copies.

// CHECK-LABEL: func.func @writes_outside_choice
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @writes_outside_choice() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<1xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        scf.if %first {
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<1xi32, 2 : i32>
        } else {
          air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %b, %o[%k0] : memref<1xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// As @writes_outside_choice with scf.index_switch.

// CHECK-LABEL: func.func @writes_outside_switch
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @writes_outside_switch() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<1xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        scf.index_switch %tx
        case 0 {
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<1xi32, 2 : i32>
          scf.yield
        }
        default {
          air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %b, %o[%k0] : memref<1xi32, 2 : i32>
          scf.yield
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// As @writes_outside_choice with affine.if.

// CHECK-LABEL: func.func @writes_outside_affine_if
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-DAG: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK-DAG: memref.alloc() : memref<4xi32, 2 : i32>

module {
  air.channel @c [1, 1]
  func.func @writes_outside_affine_if() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<1xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        affine.if affine_set<(d0) : (d0 == 0)>(%tx) {
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<1xi32, 2 : i32>
        } else {
          air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %b, %o[%k0] : memref<1xi32, 2 : i32>
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}

// -----

// As @writes_outside_choice with the scf.if in a loop: each stretch holds
// the whole loop body, both the send and the receive, so both stay shared.

// CHECK-LABEL: func.func @writes_outside_choice_in_loop
// CHECK: memref.alloc() : memref<8xi32, 2 : i32>
// CHECK: memref.alloc() : memref<4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<{{8|4}}xi32, 2 : i32>
// CHECK: memref.dealloc

module {
  air.channel @c [1, 1]
  func.func @writes_outside_choice_in_loop() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %x = memref.alloc() : memref<8xi32, 2 : i32>
      %y = memref.alloc() : memref<4xi32, 2 : i32>
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1) args(%bx=%x, %by=%y) : memref<8xi32, 2 : i32>, memref<4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %t = memref.alloc() : memref<1xi32, 2 : i32>
        %o = memref.alloc() : memref<1xi32, 2 : i32>
        %v = arith.index_cast %tx : index to i32
        %first = arith.cmpi eq, %tx, %k0 : index
        linalg.fill ins(%v : i32) outs(%bx : memref<8xi32, 2 : i32>)
        linalg.fill ins(%v : i32) outs(%by : memref<4xi32, 2 : i32>)
        %k4 = arith.constant 4 : index
        %k1 = arith.constant 1 : index
        scf.for %i = %k0 to %k4 step %k1 {
        scf.if %first {
          air.channel.put @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %a = memref.load %bx[%k0] : memref<8xi32, 2 : i32>
          memref.store %a, %o[%k0] : memref<1xi32, 2 : i32>
        } else {
          air.channel.get @c[] (%t[] [] []) : (memref<1xi32, 2 : i32>)
          %b = memref.load %by[%k0] : memref<4xi32, 2 : i32>
          memref.store %b, %o[%k0] : memref<1xi32, 2 : i32>
        }
        }
      }
      memref.dealloc %x : memref<8xi32, 2 : i32>
      memref.dealloc %y : memref<4xi32, 2 : i32>
    }
    return
  }
}
