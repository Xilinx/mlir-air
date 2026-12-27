//===- specialize-iter-arg-not-induction-var.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-specialize-channel-wrap-and-stride=scope=func | FileCheck %s

// An offset the loop carries, advanced by a constant each trip, is not its
// induction variable: folding the add into the bounds would yield the
// induction variable for the offset and shift every other use of it (a
// causal attention's mask, which reads the key block's index). The loop and
// the add stay.

// CHECK-LABEL: func.func @carried_offset
// CHECK: scf.for %[[IV:.*]] = %c0 to %c64 step %c16 iter_args(%[[OFF:.*]] = %c0)
// CHECK: memref.store %[[IV]]
// CHECK: %[[NEXT:.*]] = arith.addi %[[OFF]], %c16
// CHECK: scf.yield %[[NEXT]]
func.func @carried_offset(%m: memref<64xindex>) -> index {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r = scf.for %i = %c0 to %c64 step %c16 iter_args(%off = %c0) -> (index) {
    memref.store %i, %m[%i] : memref<64xindex>
    %next = arith.addi %off, %c16 : index
    scf.yield %next : index
  }
  return %r : index
}
