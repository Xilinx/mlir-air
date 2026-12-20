//===- shared_l1_alike_nesting.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s

// Two cores whose ops, in walk order, have the same names, but not the same
// nesting: the writer's second loop is around its read of its own buffer,
// the reader's second loop is empty and its read of the shared buffer is in
// the core's body. They do not run one kernel, and each core takes the
// buffer where its own accesses are (not the writer's outer loop, mapped to
// the reader's empty one).

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[T1:.*]] = aie.tile(0, 3)
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_cons_lock"}
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%{{.*}}, {{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_prod_lock"}
// CHECK: aie.core(%[[T1]])
// CHECK: aie.use_lock(%[[CONS]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[PROD]], Release, %{{.*}})
// CHECK: aie.core(%[[T0]])
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[CONS]], Release, %{{.*}})
module {
  func.func @nesting() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xf32, 2>
        air.herd @writer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %one = arith.constant 1.0 : f32
          %zero = arith.constant 0.0 : f32
          %own = memref.alloc() : memref<16xf32, 2>
          %v = vector.broadcast %one : f32 to vector<16xf32>
          scf.for %i = %c0 to %c4 step %c1_1 {
            scf.for %j = %c0 to %c4 step %c1_1 {
              vector.transfer_write %v, %b[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            %r = vector.transfer_read %own[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          }
        }
        air.herd @reader tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %one = arith.constant 1.0 : f32
          %zero = arith.constant 0.0 : f32
          %own = memref.alloc() : memref<16xf32, 2>
          %v = vector.broadcast %one : f32 to vector<16xf32>
          scf.for %i = %c0 to %c4 step %c1_1 {
            vector.transfer_write %v, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %r = vector.transfer_read %b[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          scf.for %j = %c0 to %c4 step %c1_1 {
          }
        }
      }
    }
    return
  }
}
