//===- async_loop_input.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// An input loop that is already async and holds no air.wait_all, followed by
// a loop the pass makes async: the second loop waits for the first.

// CHECK-LABEL: func.func @f
// CHECK: %[[L0:.*]] = scf.for {{.*}} -> (!air.async.token)
// CHECK: %[[W:.*]] = air.wait_all async [%[[L0]]]
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[W]]) -> (!air.async.token)
// CHECK: air.execute
// CHECK: memref.copy %arg1, %arg0
func.func @f(%a: memref<16xi32>, %b: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %t0) -> (!air.async.token) {
    %e = air.execute [%t] {
      memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    }
    scf.yield %e : !air.async.token
  }
  scf.for %j = %c0 to %c4 step %c1 {
    memref.copy %b, %a : memref<16xi32> to memref<16xi32>
  }
  return
}
