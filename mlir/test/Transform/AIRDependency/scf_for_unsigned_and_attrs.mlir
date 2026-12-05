//===- scf_for_unsigned_and_attrs.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// The async scf.for the pass builds keeps the loop's unsigned comparison and
// all of its attributes.

// CHECK-LABEL: func.func @unsigned_loop
// CHECK: scf.for unsigned {{.*}} iter_args({{.*}}) -> (!air.async.token) : i32
// CHECK: } {foo = 1 : i32, sym_name = "l"}
func.func @unsigned_loop(%a: memref<16xi32>, %b: memref<16xi32>, %lb: i32, %ub: i32, %st: i32) {
  scf.for unsigned %j = %lb to %ub step %st : i32 {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  } {foo = 1 : i32, sym_name = "l"}
  return
}

// A signed loop stays signed.

// CHECK-LABEL: func.func @signed_loop
// CHECK: scf.for %{{[^ ]+}} = {{.*}} iter_args({{.*}}) -> (!air.async.token) : i32
func.func @signed_loop(%a: memref<16xi32>, %b: memref<16xi32>, %lb: i32, %ub: i32, %st: i32) {
  scf.for %j = %lb to %ub step %st : i32 {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  return
}

// A loop that already carries a value keeps it, before the token.

// CHECK-LABEL: func.func @unsigned_loop_with_iter_arg
// CHECK: %[[R:.*]]:2 = scf.for unsigned {{.*}} iter_args(%{{.*}} = %{{.*}}, %{{.*}} = %{{.*}}) -> (i32, !air.async.token) : i32
// CHECK: } {bar}
// CHECK: return %[[R]]#0
func.func @unsigned_loop_with_iter_arg(%a: memref<16xi32>, %b: memref<16xi32>, %lb: i32, %ub: i32, %st: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %r = scf.for unsigned %j = %lb to %ub step %st iter_args(%acc = %c0) -> (i32) : i32 {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    %n = arith.addi %acc, %j : i32
    scf.yield %n : i32
  } {bar}
  return %r : i32
}
