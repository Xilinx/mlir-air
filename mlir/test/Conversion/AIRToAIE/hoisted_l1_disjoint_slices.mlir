//===- hoisted_l1_disjoint_slices.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// L1 buffers allocated outside a 1x4 herd whose cores touch disjoint slices.
// No tile has memory affinity with all four cores; each buffer lowers to a
// copy per core because the slices are proven disjoint.
// RUN: air-opt %s -split-input-file -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A slice handed to an external kernel in a long loop, whose induction
// variable goes to the kernel as a scalar. The slice offset uses the herd size.
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @kernel_slice_in_long_loop
module {
  func.func private @kernel(memref<16xbf16, strided<[1], offset: ?>, 2>, i32) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @kernel_slice_in_long_loop() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %buf = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%b=%buf) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c1000000 = arith.constant 1000000 : index
          %len = arith.divsi %c64, %hy : index
          %off = arith.muli %ty, %len : index
          %slice = memref.subview %b[%off] [16] [1] : memref<64xbf16, 2> to memref<16xbf16, strided<[1], offset: ?>, 2>
          scf.for %i = %c0 to %c1000000 step %c1_1 {
            %i32 = arith.index_cast %i : index to i32
            func.call @kernel(%slice, %i32) : (memref<16xbf16, strided<[1], offset: ?>, 2>, i32) -> ()
          }
          air.herd_terminator
        }
        memref.dealloc %buf : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// A slice whose size comes from a herd operand, written by a transfer that is
// in bounds in every dimension.
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @dynamic_slice_in_bounds_transfer
module {
  func.func @dynamic_slice_in_bounds_transfer() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %buf = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        %c16_0 = arith.constant 16 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%b=%buf, %n=%c16_0) : memref<64xbf16, 2>, index attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %cst = arith.constant 1.0 : bf16
          %off = arith.muli %ty, %n : index
          %slice = memref.subview %b[%off] [%n] [1] : memref<64xbf16, 2> to memref<?xbf16, strided<[1], offset: ?>, 2>
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %slice[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<?xbf16, strided<[1], offset: ?>, 2>
          air.herd_terminator
        }
        memref.dealloc %buf : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// A slice written through an offset the loop advances each iteration.
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @slice_by_running_offset
module {
  func.func @slice_by_running_offset() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %buf = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%b=%buf) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c16 = arith.constant 16 : index
          %cst = arith.constant 0.0 : bf16
          %v = vector.broadcast %cst : bf16 to vector<4xbf16>
          %start = arith.muli %ty, %c16 : index
          %end = scf.for %i = %c0 to %c4 step %c1_1 iter_args(%off = %start) -> (index) {
            vector.transfer_write %v, %b[%off] {in_bounds = [true]} : vector<4xbf16>, memref<64xbf16, 2>
            %next = arith.addi %off, %c4 : index
            scf.yield %next : index
          }
          air.herd_terminator
        }
        memref.dealloc %buf : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
