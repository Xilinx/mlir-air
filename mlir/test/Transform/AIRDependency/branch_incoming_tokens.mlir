//===- branch_incoming_tokens.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency --mlir-print-op-generic | FileCheck %s

// The ops in a branch op's regions keep the tokens from before the branch
// op that they wait for, each listed once however many regions use it, and
// each region yields a token that waits for its op. All the ops are async in
// the input, so the pass orders none of them against another: the second
// copy does not wait for the first.

// CHECK-LABEL: sym_name = "scf_if"
// CHECK: %[[T1:.*]] = "air.execute"() ({
// CHECK: %[[T2:.*]] = "air.execute"() ({
// CHECK: "scf.if"
// CHECK: %[[A:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[A]]) {id
// CHECK: %[[B:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[B]]) {id
// CHECK-LABEL: sym_name = "affine_if"
// CHECK: %[[T1:.*]] = "air.execute"() ({
// CHECK: %[[T2:.*]] = "air.execute"() ({
// CHECK: "affine.if"
// CHECK: %[[A:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[A]]) {id
// CHECK: %[[B:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[B]]) {id
// CHECK-LABEL: sym_name = "index_switch"
// CHECK: %[[T1:.*]] = "air.execute"() ({
// CHECK: %[[T2:.*]] = "air.execute"() ({
// CHECK: "scf.index_switch"
// CHECK: %[[A:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[A]]) {id
// CHECK: %[[B:.*]] = "air.execute"(%[[T1]], %[[T2]]) ({
// CHECK: "air.wait_all"(%[[B]]) {id

#set = affine_set<(d0) : (d0 >= 0)>
func.func @scf_if(%a: memref<16xi32>, %b: memref<16xi32>, %c: i1) {
  %t1 = air.execute {
    memref.copy %b, %a : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  scf.if %c {
    %e = air.execute [%t1, %t2] {
      memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    }
  } else {
    %e = air.execute [%t1, %t2] {
      memref.copy %b, %a : memref<16xi32> to memref<16xi32>
    }
  }
  return
}
func.func @affine_if(%a: memref<16xi32>, %b: memref<16xi32>, %i: index) {
  %t1 = air.execute {
    memref.copy %b, %a : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  affine.if #set(%i) {
    %e = air.execute [%t1, %t2] {
      memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    }
  } else {
    %e = air.execute [%t1, %t2] {
      memref.copy %b, %a : memref<16xi32> to memref<16xi32>
    }
  }
  return
}
func.func @index_switch(%a: memref<16xi32>, %b: memref<16xi32>, %i: index) {
  %t1 = air.execute {
    memref.copy %b, %a : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  scf.index_switch %i
  case 0 {
    %e = air.execute [%t1, %t2] {
      memref.copy %a, %b : memref<16xi32> to memref<16xi32>
    }
    scf.yield
  }
  default {
    %e = air.execute [%t1, %t2] {
      memref.copy %b, %a : memref<16xi32> to memref<16xi32>
    }
    scf.yield
  }
  return
}
