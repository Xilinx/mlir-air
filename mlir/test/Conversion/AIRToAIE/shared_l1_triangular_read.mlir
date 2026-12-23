//===- shared_l1_triangular_read.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A reader takes its neighbour's shared buffer in a triangular nest (`for j
// in 0..i` inside `for i in 0..2`), once per iteration of the loop both
// cores share, as often as the writer fills it. The nest's count is static
// (0 + 1), so the lock goes around the read, in the inner loop: hoisted above
// the `i` loop, the acquire would wait on the writer before the reader has
// done the rest of that loop's body, which the writer may wait on
// (Xilinx/mlir-air#2697: a MoE decode's router and GLU cores).

// CHECK-DAG: %[[TR:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[TR]])
// CHECK: scf.for
// CHECK-NOT: aie.use_lock
// CHECK: scf.for
// CHECK-NOT: aie.use_lock
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock(%[[L:.*]]_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: vector.transfer_read %[[L]]
// CHECK-NEXT: aie.use_lock(%[[L]]_prod_lock, Release

module {
  func.func @triangular() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %b = memref.alloc() : memref<16xf32, 2>
        air.herd @router tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%theirs=%b) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c4 = arith.constant 4 : index
          %zero = arith.constant 0.0 : f32
          %own = memref.alloc() : memref<16xf32, 2>
          scf.for %t = %c0 to %c4 step %c1_1 {
            scf.for %i = %c0 to %c2 step %c1_1 {
              scf.for %j = %c0 to %i step %c1_1 {
                %r = vector.transfer_read %theirs[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
                vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
              }
              %v = vector.broadcast %zero : f32 to vector<16xf32>
              vector.transfer_write %v, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
          }
        }
        air.herd @glu tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%b) : memref<16xf32, 2> attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %zero : f32 to vector<16xf32>
          scf.for %t = %c0 to %c4 step %c1_1 {
            vector.transfer_write %v, %mine[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
        }
      }
    }
    return
  }
}
