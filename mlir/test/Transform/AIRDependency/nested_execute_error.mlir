//===- nested_execute_error.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dependency -verify-diagnostics

// An air.execute nested in another one is rejected.

// The outer execute reads the buffer the inner one writes.
func.func @outer_reads_before_inner(%a: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %t = air.execute {
    %v = memref.load %a[%c0] : memref<16xi32>
    // expected-error @+1 {{inside an air.execute is not supported}}
    %t2 = air.execute {
      %z = arith.constant 7 : i32
      memref.store %z, %a[%c0] : memref<16xi32>
    }
  }
  return
}

// -----

// The outer execute uses the inner one's result.
func.func @outer_uses_inner_result(%a: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %t = air.execute {
    // expected-error @+1 {{inside an air.execute is not supported}}
    %t2, %i = air.execute -> (index) {
      %k = arith.constant 3 : index
      air.execute_terminator %k : index
    }
    %v = memref.load %a[%i] : memref<16xi32>
    memref.store %v, %a[%c0] : memref<16xi32>
  }
  return
}

// -----

// The inner execute is in a loop in the outer one.
func.func @inner_in_loop(%a: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = air.execute {
    scf.for %i = %c0 to %c4 step %c1 {
      // expected-error @+1 {{inside an air.execute is not supported}}
      %t2 = air.execute {
        %z = arith.constant 7 : i32
        memref.store %z, %a[%i] : memref<16xi32>
      }
    }
  }
  return
}
