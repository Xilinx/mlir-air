//===- shared_l1_callee_writes.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' --split-input-file | FileCheck %s

// One core fills a shared L1 buffer through a function the module defines,
// which takes the buffer before another memref; the other core reads it.
// What the function's body does decides (it writes the buffer), not the
// external kernels' convention that a call writes its last memref: the
// buffer gets producer / consumer locks, not a mutex.

// CHECK-LABEL: aie.device
// CHECK-NOT: _mutex_lock
// CHECK-DAG: aie.lock({{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: aie.lock({{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
module {
  func.func @callee_writes() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %scratch = memref.alloc() : memref<16xf32, 2>
          func.call @fill(%b, %scratch) : (memref<16xf32, 2>, memref<16xf32, 2>) -> ()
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
  func.func private @fill(%out: memref<16xf32, 2>, %tmp: memref<16xf32, 2>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    %v = vector.broadcast %one : f32 to vector<16xf32>
    vector.transfer_write %v, %tmp[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    vector.transfer_write %v, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    return
  }
}

// -----

// The reader passes the buffer to a function as a view an air.execute makes:
// the execute's result is the buffer too, and the function's read of it
// counts. Producer / consumer locks.

// CHECK-LABEL: aie.device
// CHECK-NOT: _mutex_lock
// CHECK-DAG: aie.lock({{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: aie.lock({{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
module {
  func.func @view_in_execute() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %one = arith.constant 1.0 : f32
          %v = vector.broadcast %one : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %t, %u = air.execute -> (memref<*xf32, 2>) {
            %c = memref.cast %b : memref<16xf32, 2> to memref<*xf32, 2>
            air.execute_terminator %c : memref<*xf32, 2>
          }
          %own = memref.alloc() : memref<16xf32, 2>
          func.call @take(%u, %own) : (memref<*xf32, 2>, memref<16xf32, 2>) -> ()
        }
      }
    }
    return
  }
  func.func private @take(%in: memref<*xf32, 2>, %out: memref<16xf32, 2>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %v = memref.reinterpret_cast %in to offset: [0], sizes: [16], strides: [1] : memref<*xf32, 2> to memref<16xf32, 2>
    %r = vector.transfer_read %v[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
    vector.transfer_write %r, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    return
  }
}

// -----

// A third core passes the buffer to a function that does not use it: that
// call is no access, and the core takes no lock.

// CHECK-LABEL: aie.device
// CHECK: %[[T2:.*]] = aie.tile(0, 4)
// CHECK: aie.core(%[[T2]])
// CHECK-NOT: aie.use_lock
// CHECK: aie.end
module {
  func.func @callee_ignores() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %one = arith.constant 1.0 : f32
          %v = vector.broadcast %one : f32 to vector<16xf32>
          vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @bystander tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 4} {
          %own = memref.alloc() : memref<16xf32, 2>
          func.call @ignore(%b, %own) : (memref<16xf32, 2>, memref<16xf32, 2>) -> ()
        }
      }
    }
    return
  }
  func.func private @ignore(%unused: memref<16xf32, 2>, %out: memref<16xf32, 2>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    %v = vector.broadcast %one : f32 to vector<16xf32>
    vector.transfer_write %v, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    return
  }
}

// -----

// The writer's function stores through what an scf.if yields of the buffer:
// what it does there is not followed, so the call may write it. Producer /
// consumer locks, not a mutex.

// CHECK-LABEL: aie.device
// CHECK-NOT: _mutex_lock
// CHECK-DAG: aie.lock({{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: aie.lock({{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
module {
  func.func @callee_writes_through_if() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %own = memref.alloc() : memref<16xf32, 2>
          func.call @fill_either(%b, %own) : (memref<16xf32, 2>, memref<16xf32, 2>) -> ()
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
  func.func private @fill_either(%out: memref<16xf32, 2>, %other: memref<16xf32, 2>) {
    %c0 = arith.constant 0 : index
    %t = arith.constant true
    %one = arith.constant 1.0 : f32
    %v = vector.broadcast %one : f32 to vector<16xf32>
    %m = scf.if %t -> (memref<16xf32, 2>) {
      scf.yield %out : memref<16xf32, 2>
    } else {
      scf.yield %other : memref<16xf32, 2>
    }
    vector.transfer_write %v, %m[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
    return
  }
}
