//===- l1_partition_slice_per_core.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// An L1 buffer allocated outside a herd, with the herd's sizes as leading
// dimensions, each core taking its slice by tile index (D46 (ii) in
// formal/docs/SEMANTICS.md). Each core's copy holds its slice only, the
// leading offsets of its subviews at 0.
// RUN: air-opt %s -split-input-file -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// CHECK-LABEL: aie.device
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<1x1x8x8xf32, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<1x4x8x8xf32, 2>
// CHECK: memref.subview %{{.*}}[0, 0, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x1x8x8xf32, 2>
// CHECK: func.func @slice_per_core
module {
  func.func private @zero(memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @slice_per_core() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %acc = memref.alloc() : memref<1x4x8x8xf32, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<1x4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %s = memref.subview %a[%tx, %ty, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x4x8x8xf32, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          func.call @zero(%s) : (memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) -> ()
          air.herd_terminator
        }
        memref.dealloc %acc : memref<1x4x8x8xf32, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The alloc is in an air.execute, as after air-dependency.
// CHECK-LABEL: aie.device
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<1x1x8x8xf32, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<1x4x8x8xf32, 2>
// CHECK: func.func @async_alloc
module {
  func.func private @zero(memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @async_alloc() {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      %s0 = air.segment @segment_0 async {
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        %t0, %acc = air.execute -> (memref<1x4x8x8xf32, 2>) {
          %m = memref.alloc() : memref<1x4x8x8xf32, 2>
          air.execute_terminator %m : memref<1x4x8x8xf32, 2>
        }
        %h1 = air.herd @h async [%t0] tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<1x4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %s = memref.subview %a[%tx, %ty, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x4x8x8xf32, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          %e = air.execute {
            func.call @zero(%s) : (memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) -> ()
          }
          air.herd_terminator
        }
        %t1 = air.execute [%h1] {
          memref.dealloc %acc : memref<1x4x8x8xf32, 2>
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The core walks the leading dimension in a loop: it does not take one slice,
// and its copy stays whole.
// CHECK-LABEL: aie.device
// CHECK: aie.buffer({{.*}}) {{.*}}: memref<4x8x8xf32, 2>
// CHECK: func.func @walks_all_slices
module {
  func.func private @zero(memref<1x8x8xf32, strided<[64, 8, 1], offset: ?>, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @walks_all_slices() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %buf = memref.alloc() : memref<4x8x8xf32, 2>
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c1_0) args(%a=%buf) : memref<4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4_1 = arith.constant 4 : index
          scf.for %i = %c0 to %c4_1 step %c1_1 {
            %s = memref.subview %a[%i, 0, 0] [1, 8, 8] [1, 1, 1] : memref<4x8x8xf32, 2> to memref<1x8x8xf32, strided<[64, 8, 1], offset: ?>, 2>
            func.call @zero(%s) : (memref<1x8x8xf32, strided<[64, 8, 1], offset: ?>, 2>) -> ()
          }
          air.herd_terminator
        }
        memref.dealloc %buf : memref<4x8x8xf32, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The air.execute yields two allocs: the slice is taken of the one the herd
// partitions, and the other keeps its size.
// CHECK-LABEL: aie.device
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<1x1x8x8xf32, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<1x4x8x8xf32, 2>
// CHECK: func.func @two_allocs
module {
  func.func private @zero(memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func private @fill(memref<16xf32, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @two_allocs() {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      %s0 = air.segment @segment_0 async {
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        %t0, %acc, %other = air.execute -> (memref<1x4x8x8xf32, 2>, memref<16xf32, 2>) {
          %m = memref.alloc() : memref<1x4x8x8xf32, 2>
          %o = memref.alloc() : memref<16xf32, 2>
          air.execute_terminator %m, %o : memref<1x4x8x8xf32, 2>, memref<16xf32, 2>
        }
        %h1 = air.herd @h async [%t0] tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<1x4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %s = memref.subview %a[%tx, %ty, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x4x8x8xf32, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          %e = air.execute {
            func.call @zero(%s) : (memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) -> ()
          }
          air.herd_terminator
        }
        %t1 = air.execute [%h1] {
          memref.dealloc %acc : memref<1x4x8x8xf32, 2>
          memref.dealloc %other : memref<16xf32, 2>
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// A cast of a core's slice is cast again to the slice's static offset: the
// copy stays whole, so the offset stays what that cast requires.
// CHECK-LABEL: aie.device
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<1x4x8x8xf32, 2>
// CHECK: func.func @cast_back_to_offset
module {
  func.func @cast_back_to_offset() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %acc = memref.alloc() : memref<1x4x8x8xf32, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<1x4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %s = memref.subview %a[%tx, %ty, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x4x8x8xf32, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          %d = memref.cast %s : memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          %f = memref.cast %d : memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: 64>, 2>
          %c0 = arith.constant 0 : index
          %x = memref.load %f[%c0, %c0, %c0, %c0] : memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: 64>, 2>
          memref.store %x, %f[%c0, %c0, %c0, %c0] : memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: 64>, 2>
          air.herd_terminator
        }
        memref.dealloc %acc : memref<1x4x8x8xf32, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
