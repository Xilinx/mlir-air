//===- unsupported_branch_op.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dependency -verify-diagnostics

// A region-branch op other than scf.if, affine.if and scf.index_switch that
// holds async work is rejected.

func.func @execute_region_with_copy(%a: memref<16xi32>, %b: memref<16xi32>) {
  // expected-error @+1 {{unknown RegionBranchOpInterface op type}}
  scf.execute_region {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    scf.yield
  }
  return
}

// -----

// The same op with nothing async in it is left alone.

// expected-no-diagnostics
func.func @execute_region_without_async_work(%a: memref<16xi32>) -> index {
  %r = scf.execute_region -> index {
    %c3 = arith.constant 3 : index
    scf.yield %c3 : index
  }
  return %r : index
}
