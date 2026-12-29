//===- shrink_memref_sizes_by_access_herd_scope.mlir -----------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-shrink-memref-sizes-by-access -split-input-file | FileCheck %s

// An L1 buffer allocated outside a herd is one buffer the herd's cores share;
// each core here writes its own row. Shrunk to one row, it is a buffer per
// core: the alloc moves into the herd, which no longer takes it, and the
// herd's ops wait for it; it is freed at the end of the herd's body.

// CHECK-LABEL: func.func @one_herd
// CHECK: air.segment
// CHECK-NOT: memref.alloc
// CHECK: air.herd @herd_0 async [%{{.*}}] tile (%[[TX:.*]], %{{.*}}) in (%{{.*}}=%{{.*}}, %{{.*}}=%{{.*}}) {
// CHECK: %[[T:.*]], %[[BUF:.*]] = air.execute -> (memref<1x16xi32, 2>) {
// CHECK-NEXT: memref.alloc() {air.shrinkage = true} : memref<1x16xi32, 2>
// CHECK: %[[F:.*]] = air.execute [%[[T]]] {
// CHECK: linalg.fill {{.*}} outs(%[[BUF]] : memref<1x16xi32, 2>)
// CHECK: air.execute [%[[F]]] {
// CHECK-NEXT: memref.dealloc %[[BUF]]
// CHECK: }
// CHECK-NOT: memref.dealloc
// CHECK: return
module {
  func.func @one_herd() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %f = air.execute {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        %t2 = air.execute [%t1] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// The herd runs in a loop: the alloc cannot move into it, which would end the
// buffer at each trip. It stays one buffer, each core's row taken by tile
// index, and is not shrunk.

// CHECK-LABEL: func.func @herd_in_loop
// CHECK: memref.alloc() : memref<2x16xi32, 2>
// CHECK-NOT: air.shrinkage
// CHECK: scf.for
// CHECK: air.herd @herd_0 {{.*}} args(%{{.*}}=%{{.*}}) : memref<2x16xi32, 2>
module {
  func.func @herd_in_loop() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c0 = arith.constant 0 : index
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %l1 = scf.for %i = %c0 to %c4 step %c1_0 iter_args(%tok = %t0) -> (!air.async.token) {
          %t1 = air.herd @herd_0 async [%tok] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
            %c0_i32 = arith.constant 0 : i32
            %f = air.execute {
              %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
              linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
            }
            %g = air.execute [%f] {
              %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
              linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>) {
              ^bb0(%x: i32):
                %y = arith.addi %x, %x : i32
                linalg.yield %y : i32
              }
            }
          }
          scf.yield %t1 : !air.async.token
        }
        %t2 = air.execute [%l1] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// Two herds of different names: they would share the buffer only through
// adjacent tiles' memory. It is not shrunk.

// CHECK-LABEL: func.func @two_herds
// CHECK: memref.alloc() : memref<2x16xi32, 2>
// CHECK-NOT: air.shrinkage
// CHECK: air.herd @herd_a
// CHECK: air.herd @herd_b
module {
  func.func @two_herds() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t1 = air.herd @herd_a async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %f = air.execute {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        %t2 = air.herd @herd_b async [%t1] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c1_i32 = arith.constant 1 : i32
          %f = air.execute {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c1_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        %t3 = air.execute [%t2] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// The herd frees the buffer itself: the alloc is not moved into it (the
// herd would free it twice), and the buffer is not shrunk.

// CHECK-LABEL: func.func @herd_frees_it
// CHECK: memref.alloc() : memref<2x16xi32, 2>
// CHECK-NOT: air.shrinkage
// CHECK: air.herd @herd_0 {{.*}} args(%{{.*}}=%{{.*}}) : memref<2x16xi32, 2>
module {
  func.func @herd_frees_it() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %f = air.execute  {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
          %d = air.execute [%f] {
            memref.dealloc %buf : memref<2x16xi32, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// A loop carries the token of an access: the loop starts after a blocking
// wait for the alloc, and the dealloc waits for the loop.

// CHECK-LABEL: func.func @loop_carries_token
// CHECK: air.herd
// CHECK: %[[T:.*]], %[[BUF:.*]] = air.execute -> (memref<1x16xi32, 2>)
// CHECK: air.wait_all [%[[T]]]
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: air.execute [{{.*}}%[[LOOP]]{{.*}}] {
// CHECK-NEXT: memref.dealloc %[[BUF]]
module {
  func.func @loop_carries_token() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %w = air.wait_all async
          %lp = scf.for %i = %c0 to %c4 step %c1_1 iter_args(%tk = %w) -> (!air.async.token) {
            %f = air.execute [%tk] {
              %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
              linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
            }
            scf.yield %f : !air.async.token
          }
        }
        %t2 = air.execute [%t1] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// An access already waits for something: it waits for the alloc too.

// CHECK-LABEL: func.func @access_with_deps
// CHECK: air.herd
// CHECK: %[[T:.*]], %[[BUF:.*]] = air.execute -> (memref<1x16xi32, 2>)
// CHECK: %[[W:.*]] = air.wait_all async
// CHECK: air.execute [%[[T]], %[[W]]] {
// CHECK-NEXT: linalg.fill {{.*}} outs(%[[BUF]]
module {
  func.func @access_with_deps() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %w = air.wait_all async
          %f = air.execute [%w] {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        %t2 = air.execute [%t1] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// An alloc not in an air.execute: the dealloc in the herd follows a wait for
// the herd's async ops.

// CHECK-LABEL: func.func @plain_alloc
// CHECK: air.herd
// CHECK: %[[BUF:.*]] = memref.alloc() {air.shrinkage = true} : memref<1x16xi32, 2>
// CHECK: %[[F:.*]] = air.execute {
// CHECK: air.wait_all [%[[F]]]
// CHECK-NEXT: memref.dealloc %[[BUF]]
module {
  func.func @plain_alloc() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %alloc = memref.alloc() : memref<2x16xi32, 2>
        %t1 = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %f = air.execute  {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        air.wait_all [%t1]
        memref.dealloc %alloc : memref<2x16xi32, 2>
      }
    }
    return
  }
}

// -----

// The outside dealloc shares an air.execute with another: only it is
// removed.

// CHECK-LABEL: func.func @shared_dealloc_execute
// CHECK: %{{.*}}, %[[OTHER:.*]] = air.execute -> (memref<16xi32, 2>)
// CHECK: %[[HERD:.*]] = air.herd
// CHECK: air.execute [%[[HERD]], %{{.*}}] {
// CHECK-NEXT: memref.dealloc %[[OTHER]] : memref<16xi32, 2>
// CHECK-NEXT: }
module {
  func.func @shared_dealloc_execute() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @segment_0 {
        %c2 = arith.constant 2 : index
        %c1_0 = arith.constant 1 : index
        %t0, %alloc = air.execute -> (memref<2x16xi32, 2>) {
          %a = memref.alloc() : memref<2x16xi32, 2>
          air.execute_terminator %a : memref<2x16xi32, 2>
        }
        %t9, %other = air.execute -> (memref<16xi32, 2>) {
          %o = memref.alloc() : memref<16xi32, 2>
          air.execute_terminator %o : memref<16xi32, 2>
        }
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c2, %sy=%c1_0) args(%buf=%alloc) : memref<2x16xi32, 2> {
          %c0_i32 = arith.constant 0 : i32
          %f = air.execute  {
            %sv = memref.subview %buf[%tx, 0] [1, 16] [1, 1] : memref<2x16xi32, 2> to memref<1x16xi32, strided<[16, 1], offset: ?>, 2>
            linalg.fill ins(%c0_i32 : i32) outs(%sv : memref<1x16xi32, strided<[16, 1], offset: ?>, 2>)
          }
        }
        %t2 = air.execute [%t1, %t9] {
          memref.dealloc %alloc : memref<2x16xi32, 2>
          memref.dealloc %other : memref<16xi32, 2>
        }
      }
    }
    return
  }
}
