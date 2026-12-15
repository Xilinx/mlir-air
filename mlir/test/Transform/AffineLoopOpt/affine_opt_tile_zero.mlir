//===- affine_opt_tile_zero.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -affine-loop-opt='affine-opt-tile-sizes=0,2' -verify-diagnostics

// A loop cannot be tiled by zero.

// expected-error@+1 {{affine-opt-tile-sizes values must be > 0}}
func.func @f(%arg0: memref<4x4xi32>) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 4 {
      %v = affine.load %arg0[%i, %j] : memref<4x4xi32>
      affine.store %v, %arg0[%i, %j] : memref<4x4xi32>
    }
  }
  return
}
