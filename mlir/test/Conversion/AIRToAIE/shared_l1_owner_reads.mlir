//===- shared_l1_owner_reads.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' --split-input-file -verify-diagnostics | FileCheck %s

// A shared L1 buffer with one writer core, which also reads it, and one
// reader core (the row-split GEMM's halves: each core multiplies with the
// half it dequantized and its partner's). The writer's reads take no locks:
// no other core writes the buffer, and its next write waits on the producer
// lock until the reader has taken this one. Its write is bracketed by the
// producer / consumer locks, the reader's read by the consumer / producer
// locks.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[T1:.*]] = aie.tile(0, 3)
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
// CHECK-DAG: %[[BUF:.*]] = aie.buffer(%{{.*}}) {sym_name = "shared_l1{{.*}}"} : memref<16xf32, 2>

// the reader
// CHECK: aie.core(%[[T1]])
// CHECK: aie.use_lock(%[[CONS]], AcquireGreaterEqual, %{{.*}})
// CHECK: vector.transfer_read %[[BUF]]
// CHECK: aie.use_lock(%[[PROD]], Release, %{{.*}})

// the writer: its write locked, its read after the release, unlocked
// CHECK: aie.core(%[[T0]])
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %{{.*}})
// CHECK: vector.transfer_write {{.*}}, %[[BUF]]
// CHECK: aie.use_lock(%[[CONS]], Release, %{{.*}})
// CHECK-NOT: aie.use_lock
// CHECK: vector.transfer_read %[[BUF]]
// CHECK-NOT: aie.use_lock
// CHECK: aie.end

module {
  func.func @owner_reads() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %one = arith.constant 1.0 : f32
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %one : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
      }
    }
    return
  }
}

// -----

// Two writers which also read: neither's reads can go unlocked (the other
// may be writing), and the producer / consumer locks cannot order them.

module {
  func.func @two_writers_read() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        // expected-error @below {{a core both writes and reads this shared L1 buffer}}
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @w0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %one = arith.constant 1.0 : f32
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %one : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
        }
        air.herd @w1 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %two = arith.constant 2.0 : f32
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %two : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
        }
      }
    }
    return
  }
}

// -----

// The only writer core both reads and writes the buffer in one call (a
// function that updates it): that access is a write. The writer takes the
// producer lock first and publishes; it never waits on the consumer lock.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
// CHECK: aie.core(%[[T0]])
// CHECK-NOT: aie.use_lock(%[[CONS]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %{{.*}})
// CHECK-NOT: aie.use_lock(%[[CONS]], AcquireGreaterEqual
// CHECK: func.call @update
// CHECK: aie.use_lock(%[[CONS]], Release, %{{.*}})
// CHECK: aie.end
module {
  func.func @owner_updates() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          func.call @update(%b) : (memref<16xf32, 2>) -> ()
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
      }
    }
    return
  }
  func.func private @update(%x: memref<16xf32, 2>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %r = vector.transfer_read %x[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
    %s = arith.addf %r, %r : vector<16xf32>
    vector.transfer_write %s, %x[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    return
  }
}

// -----

// The only writer core also reads the buffer, but a DMA fills it too: the
// DMA may overwrite it under the writer's unlocked reads, so the writer's
// reads are not its own business, and the locks cannot order them.

module {
  air.channel @in [1, 1]
  func.func @owner_and_dma() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        // expected-error @below {{a core both writes and reads this shared L1 buffer}}
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %one = arith.constant 1.0 : f32
          %zero = arith.constant 0.0 : f32
          air.channel.get @in[] (%b[] [] []) : (memref<16xf32, 2>)
          %v = vector.broadcast %one : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
      }
    }
    return
  }
}
