//===- shared_l1_untokened.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// An L1 buffer that two or more cores share, through their compute or through
// their tiles' DMAs, must be handed over with counting tokens (air.token);
// without them nothing orders the accesses, and the conversion fails. A buffer
// that one core alone touches needs no tokens and gets no locks.

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' --split-input-file -verify-diagnostics | FileCheck %s

// A writer herd and a reader herd.

module {
  func.func @shared_l1_producer_consumer() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<64x64xbf16, 2>
        %c0_0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index

        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @herd_producer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=2} {
          %cst = arith.constant 1.0 : bf16
          %c0_2 = arith.constant 0 : index
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %shared_buf[%c0_2, %c0_2] {in_bounds = [true]} : vector<16xbf16>, memref<64x64xbf16, 2>
          air.herd_terminator
        }

        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_consumer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=3} {
          %cst = arith.constant 0.0 : bf16
          %c0_3 = arith.constant 0 : index
          %v = vector.transfer_read %shared_buf[%c0_3, %c0_3], %cst {in_bounds = [true]} : memref<64x64xbf16, 2>, vector<16xbf16>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// Two writer herds.

module {
  func.func @two_writers() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<32x32xi32, 2>
        %c1_1 = arith.constant 1 : index

        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @herd_a tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<32x32xi32, 2> attributes {x_loc=0, y_loc=2} {
          %c0_2 = arith.constant 0 : index
          %cst = arith.constant 42 : i32
          %v = vector.broadcast %cst : i32 to vector<8xi32>
          vector.transfer_write %v, %shared_buf[%c0_2, %c0_2] {in_bounds = [true]} : vector<8xi32>, memref<32x32xi32, 2>
          air.herd_terminator
        }

        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_b tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<32x32xi32, 2> attributes {x_loc=0, y_loc=3} {
          %c0_3 = arith.constant 0 : index
          %cst = arith.constant 99 : i32
          %v = vector.broadcast %cst : i32 to vector<8xi32>
          vector.transfer_write %v, %shared_buf[%c0_3, %c0_3] {in_bounds = [true]} : vector<8xi32>, memref<32x32xi32, 2>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// A write through a view of the buffer is an access to it.

module {
  func.func @shared_l1_with_subview() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<64x64xf32, 2>
        %c1_1 = arith.constant 1 : index

        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @herd_producer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xf32, 2> attributes {x_loc=0, y_loc=2} {
          %c0_2 = arith.constant 0 : index
          %c16 = arith.constant 16 : index
          %subview = memref.subview %shared_buf[0, 0][16, 16][1, 1] : memref<64x64xf32, 2> to memref<16x16xf32, strided<[64, 1]>, 2>
          %cst = arith.constant 3.14 : f32
          %v = vector.broadcast %cst : f32 to vector<16xf32>
          vector.transfer_write %v, %subview[%c0_2, %c0_2] {in_bounds = [true]} : vector<16xf32>, memref<16x16xf32, strided<[64, 1]>, 2>
          air.herd_terminator
        }

        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_consumer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xf32, 2> attributes {x_loc=0, y_loc=3} {
          %cst = arith.constant 0.0 : f32
          %c0_3 = arith.constant 0 : index
          %v = vector.transfer_read %shared_buf[%c0_3, %c0_3], %cst {in_bounds = [true]} : memref<64x64xf32, 2>, vector<16xf32>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// Two writer cores and a reader core.

module {
  func.func @multi_producer_shared_l1() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 3 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<64x64xbf16, 2>
        %c0_0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index

        // expected-note @below {{accessed by the core at (0, 2)}}
        // expected-note @below {{accessed by the core at (1, 2)}}
        air.herd @herd_producer tile (%tx, %ty) in (%sx=%c2_2, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=2} {
          %c0_h = arith.constant 0 : index
          %cst = arith.constant 1.0 : bf16
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %shared_buf[%tx, %c0_h] {in_bounds = [true]} : vector<16xbf16>, memref<64x64xbf16, 2>
          air.herd_terminator
        }

        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_consumer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=3} {
          %c0_h = arith.constant 0 : index
          %cst0 = arith.constant 0.0 : bf16
          %v = vector.transfer_read %shared_buf[%c0_h, %c0_h], %cst0 {in_bounds = [true]} : memref<64x64xbf16, 2>, vector<16xbf16>
          air.herd_terminator
        }

        memref.dealloc %alloc_shared : memref<64x64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The buffer is passed to two herds, but only one touches it: no tokens are
// needed, and none of its locks are made.

// CHECK-LABEL: aie.device
// CHECK: aie.buffer({{.*}}) {sym_name = "shared_l1{{.*}}"} : memref<64x64xbf16, 2>
// CHECK-NOT: aie.lock
// CHECK-NOT: aie.use_lock
// CHECK: airrt.segment_metadata

module {
  func.func @one_participant() {
    %c1 = arith.constant 1 : index
    air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) {
      air.segment @segment_0 {
        %alloc_shared = memref.alloc() : memref<64x64xbf16, 2>
        %c1_1 = arith.constant 1 : index
        air.herd @herd_writer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=2} {
          %cst = arith.constant 1.0 : bf16
          %c0_2 = arith.constant 0 : index
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %shared_buf[%c0_2, %c0_2] {in_bounds = [true]} : vector<16xbf16>, memref<64x64xbf16, 2>
        }
        air.herd @herd_idle tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<64x64xbf16, 2> attributes {x_loc=0, y_loc=3} {
        }
        memref.dealloc %alloc_shared : memref<64x64xbf16, 2>
      }
    }
    return
  }
}

// -----

// One core writes the buffer and the other core's DMA sends it: the DMA is a
// participant too.

air.channel @out []
func.func @core_and_dma(%arg0: memref<16xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<16xi32> {
    air.segment @s {
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
      %buf = memref.alloc() : memref<16xi32, 2 : i32>
      // expected-note @below {{accessed by the core at (0, 2)}}
      // expected-note @below {{accessed by the core at (0, 3)}}
      air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf) : memref<16xi32, 2 : i32> attributes {x_loc=0, y_loc=2} {
        %k0 = arith.constant 0 : index
        %v = arith.constant 7 : i32
        %first = arith.cmpi eq, %ty, %k0 : index
        scf.if %first {
          air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
        } else {
          memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
        }
      }
      memref.dealloc %buf : memref<16xi32, 2 : i32>
    }
    air.channel.get @out[] (%o[] [] []) : (memref<16xi32>)
  }
  return
}

// -----

// The reader takes the buffer through an arith.select: it takes part all the
// same.

module {
  func.func @read_through_select() {
    %c1 = arith.constant 1 : index
    air.launch (%arg2) in (%arg4=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<16xi32, 2>
        %c1_1 = arith.constant 1 : index
        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @herd_writer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<16xi32, 2> attributes {x_loc=0, y_loc=2} {
          %c0 = arith.constant 0 : index
          %v = arith.constant 7 : i32
          memref.store %v, %shared_buf[%c0] : memref<16xi32, 2>
        }
        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_reader tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<16xi32, 2> attributes {x_loc=0, y_loc=3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0 : i32
          %own = memref.alloc() : memref<16xi32, 2>
          %flag = memref.load %own[%c0] : memref<16xi32, 2>
          %s2 = arith.cmpi eq, %flag, %zero : i32
          %src = arith.select %s2, %shared_buf, %own : memref<16xi32, 2>
          %v = memref.load %src[%c0] : memref<16xi32, 2>
          memref.store %v, %own[%c0] : memref<16xi32, 2>
          memref.dealloc %own : memref<16xi32, 2>
        }
        memref.dealloc %alloc_shared : memref<16xi32, 2>
      }
    }
    return
  }
}

// -----

// The reader takes the buffer through a loop's iter_args: it takes part all
// the same.

module {
  func.func @read_through_iter_args() {
    %c1 = arith.constant 1 : index
    air.launch (%arg2) in (%arg4=%c1) {
      air.segment @segment_0 {
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %alloc_shared = memref.alloc() : memref<16xi32, 2>
        %c1_1 = arith.constant 1 : index
        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @herd_writer tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<16xi32, 2> attributes {x_loc=0, y_loc=2} {
          %c0 = arith.constant 0 : index
          %v = arith.constant 7 : i32
          memref.store %v, %shared_buf[%c0] : memref<16xi32, 2>
        }
        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @herd_reader tile (%tx, %ty) in (%sx=%c1_1, %sy=%c1_1) args(%shared_buf=%alloc_shared) : memref<16xi32, 2> attributes {x_loc=0, y_loc=3} {
          %c0 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %own = memref.alloc() : memref<16xi32, 2>
          %r = scf.for %i = %c0 to %c4 step %c1_2 iter_args(%m = %shared_buf) -> (memref<16xi32, 2>) {
            %v = memref.load %m[%i] : memref<16xi32, 2>
            memref.store %v, %own[%i] : memref<16xi32, 2>
            scf.yield %m : memref<16xi32, 2>
          }
          memref.dealloc %own : memref<16xi32, 2>
        }
        memref.dealloc %alloc_shared : memref<16xi32, 2>
      }
    }
    return
  }
}

// -----

// Only the core at ty == 0 touches the buffer; the other core's copy of that
// branch never runs there. One core takes part: no tokens are needed, and no
// locks are made.

// CHECK-LABEL: aie.device
// CHECK-NOT: aie.lock
// CHECK-NOT: aie.use_lock
// CHECK: airrt.segment_metadata

module {
  func.func @one_core_by_tile_index() {
    %c1 = arith.constant 1 : index
    air.launch (%arg2) in (%arg4=%c1) {
      air.segment @segment_0 {
        %alloc_shared = memref.alloc() : memref<16xi32, 2>
        %c1_1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        air.herd @herd_h tile (%tx, %ty) in (%sx=%c1_1, %sy=%c2) args(%shared_buf=%alloc_shared) : memref<16xi32, 2> attributes {x_loc=0, y_loc=2} {
          %c0 = arith.constant 0 : index
          %v = arith.constant 7 : i32
          %first = arith.cmpi eq, %ty, %c0 : index
          scf.if %first {
            memref.store %v, %shared_buf[%c0] : memref<16xi32, 2>
          }
        }
        memref.dealloc %alloc_shared : memref<16xi32, 2>
      }
    }
    return
  }
}
