//===- shared_l1_exchange_depth.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s

// Two cores trade halves each K step (a row-split GEMM): each fills its own
// shared buffer, under a loop that may not run (a mode the run-time picks),
// and reads its partner's in an inner loop over row groups. Both hand each
// buffer over once per K step: the locks go in the K loop, the depth both
// cores' accesses share, around the accesses (the partner's half is taken
// after this core has filled its own, which the partner waits for).

// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[T0]])
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock(%[[P0:.*]]_prod_lock, AcquireGreaterEqual
// CHECK: func.call
// CHECK-NEXT: aie.use_lock(%[[P0]]_cons_lock, Release
// CHECK-NEXT: aie.use_lock(%[[P1:.*]]_cons_lock, AcquireGreaterEqual
// CHECK: func.call
// CHECK-NEXT: aie.use_lock(%[[P1]]_prod_lock, Release
// CHECK-NEXT: }

module {
  func.func @exchange(%arg0: i32, %arg1: i32) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%m=%arg0, %n=%arg1) : i32, i32 {
      air.segment @s args(%m2=%m, %n2=%n) : i32, i32 {
        %c1_0 = arith.constant 1 : index
        %h0 = memref.alloc() : memref<64xf32, 2>
        %h1 = memref.alloc() : memref<64xf32, 2>
        air.herd @c0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h0, %theirs=%h1, %mode=%m2, %groups=%n2) : memref<64xf32, 2>, memref<64xf32, 2>, i32, i32 attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c0_i = arith.constant 0 : i32
          %c1_i = arith.constant 1 : i32
          %c16_i = arith.constant 16 : i32
          %z = arith.constant 0.0 : f32
          %v = vector.broadcast %z : f32 to vector<64xf32>
          %acc = memref.alloc() : memref<64xf32, 2>
          scf.for %k = %c0_i to %c16_i step %c1_i : i32 {
            scf.for %on = %c0_i to %mode step %c1_i : i32 {
              vector.transfer_write %v, %mine[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 2>
            }
            scf.for %g = %c0_i to %groups step %c1_i : i32 {
              %r = vector.transfer_read %theirs[%c0], %z {in_bounds = [true]} : memref<64xf32, 2>, vector<64xf32>
              vector.transfer_write %r, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 2>
            }
          }
        }
        air.herd @c1 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h1, %theirs=%h0, %mode=%m2, %groups=%n2) : memref<64xf32, 2>, memref<64xf32, 2>, i32, i32 attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c0_i = arith.constant 0 : i32
          %c1_i = arith.constant 1 : i32
          %c16_i = arith.constant 16 : i32
          %z = arith.constant 0.0 : f32
          %v = vector.broadcast %z : f32 to vector<64xf32>
          %acc = memref.alloc() : memref<64xf32, 2>
          scf.for %k = %c0_i to %c16_i step %c1_i : i32 {
            scf.for %on = %c0_i to %mode step %c1_i : i32 {
              vector.transfer_write %v, %mine[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 2>
            }
            scf.for %g = %c0_i to %groups step %c1_i : i32 {
              %r = vector.transfer_read %theirs[%c0], %z {in_bounds = [true]} : memref<64xf32, 2>, vector<64xf32>
              vector.transfer_write %r, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 2>
            }
          }
        }
      }
    }
    return
  }
}
