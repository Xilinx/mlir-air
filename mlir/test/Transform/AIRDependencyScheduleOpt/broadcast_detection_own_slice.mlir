//===- broadcast_detection_own_slice.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -air-broadcast-detection --split-input-file -mlir-print-local-scope | FileCheck %s

// A copy into an L1 buffer partitioned by tile index, which the herd takes:
// each core writes its own slice, selected in the leading dimensions of size 1
// by its tile ids. Where it lands does not change what it carries: the source
// varies with the row only, so the copy is broadcast along each row.

// CHECK-LABEL: func.func @own_slice
// CHECK: air.dma_memcpy_nd {{.*}}broadcast_pattern = affine_set<(d0, d1)[s0] : (d0 - s0 == 0, d1 >= 0, -d1 + 1 >= 0, s0 >= 0, -s0 + 1 >= 0)>

func.func @own_slice(%arg0: memref<32x16xbf16>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls=%c1) args(%a=%arg0) : memref<32x16xbf16> {
    air.segment @seg args(%sa=%a) : memref<32x16xbf16> {
      %c2 = arith.constant 2 : index
      %l2 = memref.alloc() : memref<32x16xbf16, 1>
      %l1 = memref.alloc() : memref<2x2x16xbf16, 2>
      air.dma_memcpy_nd (%l2[] [] [], %sa[] [] []) : (memref<32x16xbf16, 1>, memref<32x16xbf16>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2, %b=%l1) : memref<32x16xbf16, 1>, memref<2x2x16xbf16, 2> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %row = arith.muli %tx, %c16 : index
        air.dma_memcpy_nd (%b[%tx, %ty, %c0] [%c1_h, %c1_h, %c16] [%c32, %c16, %c1_h], %h2[%row, %c0] [%c1_h, %c16] [%c16, %c1_h]) : (memref<2x2x16xbf16, 2>, memref<32x16xbf16, 1>)
      }
      memref.dealloc %l1 : memref<2x2x16xbf16, 2>
      memref.dealloc %l2 : memref<32x16xbf16, 1>
    }
  }
  return
}

// -----

// The same copy into a buffer allocated in the herd: its offsets are places
// in each core's own buffer, which differ between cores, so it is not a
// broadcast.

// CHECK-LABEL: func.func @buffer_in_herd
// CHECK: air.dma_memcpy_nd
// CHECK-NOT: broadcast_pattern
// CHECK: return

func.func @buffer_in_herd(%arg0: memref<32x16xbf16>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls=%c1) args(%a=%arg0) : memref<32x16xbf16> {
    air.segment @seg args(%sa=%a) : memref<32x16xbf16> {
      %c2 = arith.constant 2 : index
      %l2 = memref.alloc() : memref<32x16xbf16, 1>
      air.dma_memcpy_nd (%l2[] [] [], %sa[] [] []) : (memref<32x16xbf16, 1>, memref<32x16xbf16>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2) : memref<32x16xbf16, 1> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %b = memref.alloc() : memref<2x2x16xbf16, 2>
        %row = arith.muli %tx, %c16 : index
        air.dma_memcpy_nd (%b[%tx, %ty, %c0] [%c1_h, %c1_h, %c16] [%c32, %c16, %c1_h], %h2[%row, %c0] [%c1_h, %c16] [%c16, %c1_h]) : (memref<2x2x16xbf16, 2>, memref<32x16xbf16, 1>)
        memref.dealloc %b : memref<2x2x16xbf16, 2>
      }
      memref.dealloc %l2 : memref<32x16xbf16, 1>
    }
  }
  return
}

// -----

// A tile id in a destination dimension wider than 1 (each core writes its own
// two rows): not the core's slice of a buffer partitioned by tile index, so the
// copy is not a broadcast.

// CHECK-LABEL: func.func @wide_dim
// CHECK: air.dma_memcpy_nd
// CHECK-NOT: broadcast_pattern
// CHECK: return

func.func @wide_dim(%arg0: memref<32x16xbf16>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls=%c1) args(%a=%arg0) : memref<32x16xbf16> {
    air.segment @seg args(%sa=%a) : memref<32x16xbf16> {
      %c2 = arith.constant 2 : index
      %l2 = memref.alloc() : memref<32x16xbf16, 1>
      %l1 = memref.alloc() : memref<4x2x16xbf16, 2>
      air.dma_memcpy_nd (%l2[] [] [], %sa[] [] []) : (memref<32x16xbf16, 1>, memref<32x16xbf16>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2, %b=%l1) : memref<32x16xbf16, 1>, memref<4x2x16xbf16, 2> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %row = arith.muli %tx, %c16 : index
        %pair = arith.muli %ty, %c2_h : index
        air.dma_memcpy_nd (%b[%pair, %tx, %c0] [%c2_h, %c1_h, %c16] [%c32, %c16, %c1_h], %h2[%row, %c0] [%c2_h, %c16] [%c16, %c1_h]) : (memref<4x2x16xbf16, 2>, memref<32x16xbf16, 1>)
      }
      memref.dealloc %l1 : memref<4x2x16xbf16, 2>
      memref.dealloc %l2 : memref<32x16xbf16, 1>
    }
  }
  return
}

// -----

// A source that varies with both tile ids is not a broadcast, whatever the
// destination.

// CHECK-LABEL: func.func @both_ids_in_source
// CHECK: air.dma_memcpy_nd
// CHECK-NOT: broadcast_pattern
// CHECK: return

func.func @both_ids_in_source(%arg0: memref<32x16xbf16>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls=%c1) args(%a=%arg0) : memref<32x16xbf16> {
    air.segment @seg args(%sa=%a) : memref<32x16xbf16> {
      %c2 = arith.constant 2 : index
      %l2 = memref.alloc() : memref<32x16xbf16, 1>
      %l1 = memref.alloc() : memref<2x2x16xbf16, 2>
      air.dma_memcpy_nd (%l2[] [] [], %sa[] [] []) : (memref<32x16xbf16, 1>, memref<32x16xbf16>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2, %b=%l1) : memref<32x16xbf16, 1>, memref<2x2x16xbf16, 2> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %row = arith.muli %tx, %c16 : index
        air.dma_memcpy_nd (%b[%tx, %ty, %c0] [%c1_h, %c1_h, %c16] [%c32, %c16, %c1_h], %h2[%row, %ty] [%c1_h, %c16] [%c16, %c1_h]) : (memref<2x2x16xbf16, 2>, memref<32x16xbf16, 1>)
      }
      memref.dealloc %l1 : memref<2x2x16xbf16, 2>
      memref.dealloc %l2 : memref<32x16xbf16, 1>
    }
  }
  return
}

// -----

// The same, with an offset of the slice computed in the herd (air-dependency
// puts it in an air.execute): still the core's own slice, still a broadcast.

// CHECK-LABEL: func.func @own_slice_computed_offset
// CHECK: air.execute
// CHECK: air.dma_memcpy_nd {{.*}}broadcast_pattern = affine_set<(d0, d1)[s0] : (d0 - s0 == 0, d1 >= 0, -d1 + 1 >= 0, s0 >= 0, -s0 + 1 >= 0)>

func.func @own_slice_computed_offset(%arg0: memref<32x16xbf16>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%ls=%c1) args(%a=%arg0) : memref<32x16xbf16> {
    air.segment @seg args(%sa=%a) : memref<32x16xbf16> {
      %c2 = arith.constant 2 : index
      %l2 = memref.alloc() : memref<32x16xbf16, 1>
      %l1 = memref.alloc() : memref<2x2x16xbf16, 2>
      air.dma_memcpy_nd (%l2[] [] [], %sa[] [] []) : (memref<32x16xbf16, 1>, memref<32x16xbf16>)
      air.herd @herd_0 tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2, %b=%l1) : memref<32x16xbf16, 1>, memref<2x2x16xbf16, 2> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %row = arith.muli %tx, %c16 : index
        %col = arith.muli %ty, %c1_h : index
        air.dma_memcpy_nd (%b[%tx, %col, %c0] [%c1_h, %c1_h, %c16] [%c32, %c16, %c1_h], %h2[%row, %c0] [%c1_h, %c16] [%c16, %c1_h]) : (memref<2x2x16xbf16, 2>, memref<32x16xbf16, 1>)
      }
      memref.dealloc %l1 : memref<2x2x16xbf16, 2>
      memref.dealloc %l2 : memref<32x16xbf16, 1>
    }
  }
  return
}

