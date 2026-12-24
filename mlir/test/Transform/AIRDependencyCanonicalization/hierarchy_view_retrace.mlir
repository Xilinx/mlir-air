//===- hierarchy_view_retrace.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency-canonicalize -split-input-file | FileCheck %s

// An op that depends on a herd is re-traced through the memrefs it accesses.
// The herd accesses the buffer through a view (collapse_shape), so the view's
// users count too: the dealloc still waits for the herd that reads the buffer.

// CHECK-LABEL: func.func @dealloc_after_herd_reading_view
// CHECK: %[[HERD:.*]] = air.herd @herd async
// CHECK: air.execute [%[[HERD]]] {
// CHECK-NEXT: memref.dealloc

func.func @dealloc_after_herd_reading_view(%arg0: memref<256xbf16>) {
  %0 = air.segment @seg async args(%arg1=%arg0) : memref<256xbf16> {
    %c1 = arith.constant 1 : index
    %t0, %buf = air.execute -> (memref<256x1xbf16, 1 : i32>) {
      %a = memref.alloc() : memref<256x1xbf16, 1 : i32>
      air.execute_terminator %a : memref<256x1xbf16, 1 : i32>
    }
    %1 = air.dma_memcpy_nd async [%t0] (%buf[] [] [], %arg1[] [] []) : (memref<256x1xbf16, 1 : i32>, memref<256xbf16>)
    air.wait_all [%t0]
    %view = memref.collapse_shape %buf [[0, 1]] : memref<256x1xbf16, 1 : i32> into memref<256xbf16, 1 : i32>
    %2 = air.herd @herd async [%1] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%v=%view) : memref<256xbf16, 1 : i32> {
      %t1, %l1 = air.execute -> (memref<256xbf16, 2 : i32>) {
        %a = memref.alloc() : memref<256xbf16, 2 : i32>
        air.execute_terminator %a : memref<256xbf16, 2 : i32>
      }
      %3 = air.dma_memcpy_nd async [%t1] (%l1[] [] [], %v[] [] []) : (memref<256xbf16, 2 : i32>, memref<256xbf16, 1 : i32>)
      %t2 = air.execute [%3] {
        memref.dealloc %l1 : memref<256xbf16, 2 : i32>
      }
    }
    %t3 = air.execute [%2] {
      memref.dealloc %buf : memref<256x1xbf16, 1 : i32>
    }
  }
  return
}

// -----

// A herd that depends on a herd is re-traced the same way. The first herd
// writes the buffer through one view and the second reads it through another:
// the second still waits for the first.

// CHECK-LABEL: func.func @herd_after_herd_through_views
// CHECK: %[[FIRST:.*]] = air.herd @first async
// CHECK: air.herd @second async [{{.*}}%[[FIRST]]{{.*}}]

func.func @herd_after_herd_through_views() {
  %0 = air.segment @seg async {
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.0 : bf16
    %t0, %buf = air.execute -> (memref<256x1xbf16, 1 : i32>) {
      %a = memref.alloc() : memref<256x1xbf16, 1 : i32>
      air.execute_terminator %a : memref<256x1xbf16, 1 : i32>
    }
    air.wait_all [%t0]
    %w = memref.collapse_shape %buf [[0, 1]] : memref<256x1xbf16, 1 : i32> into memref<256xbf16, 1 : i32>
    %1 = air.herd @first async [%t0] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%v=%w) : memref<256xbf16, 1 : i32> {
      %c0 = arith.constant 0.0 : bf16
      %t1 = air.execute {
        linalg.fill ins(%c0 : bf16) outs(%v : memref<256xbf16, 1 : i32>)
      }
    }
    %r = memref.collapse_shape %buf [[0, 1]] : memref<256x1xbf16, 1 : i32> into memref<256xbf16, 1 : i32>
    %2 = air.herd @second async [%1] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%v=%r) : memref<256xbf16, 1 : i32> {
      %t1, %l1 = air.execute -> (memref<256xbf16, 2 : i32>) {
        %a = memref.alloc() : memref<256xbf16, 2 : i32>
        air.execute_terminator %a : memref<256xbf16, 2 : i32>
      }
      %3 = air.dma_memcpy_nd async [%t1] (%l1[] [] [], %v[] [] []) : (memref<256xbf16, 2 : i32>, memref<256xbf16, 1 : i32>)
    }
  }
  return
}

// -----

// Views of part of the buffer are not followed. The second herd reads the
// right half; the get writing the left half is not a dependency of it. It
// could not be: the get's put is inside the second herd, so waiting for the
// get would deadlock.

// CHECK-LABEL: func.func @sibling_subview_not_followed
// CHECK: %[[FIRST:.*]] = air.herd @first async
// CHECK: %[[GET:.*]] = air.channel.get async
// CHECK: air.herd @second async [%[[FIRST]]]

air.channel @chan [1, 1]
func.func @sibling_subview_not_followed() {
  %0 = air.segment @seg async {
    %c1 = arith.constant 1 : index
    %t0, %buf = air.execute -> (memref<2x64xbf16, 1 : i32>) {
      %a = memref.alloc() : memref<2x64xbf16, 1 : i32>
      air.execute_terminator %a : memref<2x64xbf16, 1 : i32>
    }
    air.wait_all [%t0]
    %left = memref.subview %buf[0, 0] [1, 64] [1, 1] : memref<2x64xbf16, 1 : i32> to memref<64xbf16, strided<[1]>, 1 : i32>
    %right = memref.subview %buf[1, 0] [1, 64] [1, 1] : memref<2x64xbf16, 1 : i32> to memref<64xbf16, strided<[1], offset: 64>, 1 : i32>
    %1 = air.herd @first async [%t0] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%v=%right) : memref<64xbf16, strided<[1], offset: 64>, 1 : i32> {
      %c0 = arith.constant 0.0 : bf16
      %t1 = air.execute {
        linalg.fill ins(%c0 : bf16) outs(%v : memref<64xbf16, strided<[1], offset: 64>, 1 : i32>)
      }
    }
    %2 = air.channel.get async [%t0] @chan[] (%left[] [] []) : (memref<64xbf16, strided<[1]>, 1 : i32>)
    %3 = air.herd @second async [%1] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%v=%right) : memref<64xbf16, strided<[1], offset: 64>, 1 : i32> {
      %t1, %l1 = air.execute -> (memref<64xbf16, 2 : i32>) {
        %a = memref.alloc() : memref<64xbf16, 2 : i32>
        air.execute_terminator %a : memref<64xbf16, 2 : i32>
      }
      %4 = air.dma_memcpy_nd async [%t1] (%l1[] [] [], %v[] [] []) : (memref<64xbf16, 2 : i32>, memref<64xbf16, strided<[1], offset: 64>, 1 : i32>)
      %5 = air.channel.put async [%4] @chan[] (%l1[] [] []) : (memref<64xbf16, 2 : i32>)
    }
  }
  return
}
