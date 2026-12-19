//===- hierarchy_arg_reshape_view.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -split-input-file | FileCheck %s

// A herd that gets a buffer through a reshape view reads the buffer: it waits
// for the DMA that writes the buffer, as it does when it gets the buffer itself
// or a memref.subview of it.

// CHECK-LABEL: func.func @collapse
// CHECK: %[[DMA:.*]] = air.dma_memcpy_nd async
// CHECK: memref.collapse_shape
// CHECK: air.herd @herd async [{{.*}}%[[DMA]]{{.*}}]
module {
  func.func @collapse(%arg0: memref<256xbf16>) {
    air.launch () in () args(%a=%arg0) : memref<256xbf16> {
      air.segment @seg args(%b=%a) : memref<256xbf16> {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<256x1xbf16, 1 : i32>
        air.dma_memcpy_nd (%l2[] [] [], %b[] [] []) : (memref<256x1xbf16, 1 : i32>, memref<256xbf16>)
        %view = memref.collapse_shape %l2 [[0, 1]] : memref<256x1xbf16, 1 : i32> into memref<256xbf16, 1 : i32>
        air.herd @herd tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%v=%view) : memref<256xbf16, 1 : i32> {
          %l1 = memref.alloc() : memref<256xbf16, 2 : i32>
          air.dma_memcpy_nd (%l1[] [] [], %v[] [] []) : (memref<256xbf16, 2 : i32>, memref<256xbf16, 1 : i32>)
          memref.dealloc %l1 : memref<256xbf16, 2 : i32>
        }
        memref.dealloc %l2 : memref<256x1xbf16, 1 : i32>
      }
    }
    return
  }
}

// -----

// CHECK-LABEL: func.func @expand
// CHECK: %[[DMA:.*]] = air.dma_memcpy_nd async
// CHECK: memref.expand_shape
// CHECK: air.herd @herd async [{{.*}}%[[DMA]]{{.*}}]
module {
  func.func @expand(%arg0: memref<256xbf16>) {
    air.launch () in () args(%a=%arg0) : memref<256xbf16> {
      air.segment @seg args(%b=%a) : memref<256xbf16> {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<256xbf16, 1 : i32>
        air.dma_memcpy_nd (%l2[] [] [], %b[] [] []) : (memref<256xbf16, 1 : i32>, memref<256xbf16>)
        %view = memref.expand_shape %l2 [[0, 1]] output_shape [256, 1] : memref<256xbf16, 1 : i32> into memref<256x1xbf16, 1 : i32>
        air.herd @herd tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%v=%view) : memref<256x1xbf16, 1 : i32> {
          %l1 = memref.alloc() : memref<256x1xbf16, 2 : i32>
          air.dma_memcpy_nd (%l1[] [] [], %v[] [] []) : (memref<256x1xbf16, 2 : i32>, memref<256x1xbf16, 1 : i32>)
          memref.dealloc %l1 : memref<256x1xbf16, 2 : i32>
        }
        memref.dealloc %l2 : memref<256xbf16, 1 : i32>
      }
    }
    return
  }
}
