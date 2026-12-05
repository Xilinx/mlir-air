//===- branch_incoming_tokens.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency --mlir-print-op-generic | FileCheck %s

// The wait_all before a branch op lists each incoming token once, however
// many regions use it.

// CHECK-LABEL: sym_name = "scf_if"
// CHECK: "air.wait_all"(%{{[0-9]+}}, %{{[0-9]+}}) {id
// CHECK: "scf.if"
// CHECK-LABEL: sym_name = "affine_if"
// CHECK: "air.wait_all"(%{{[0-9]+}}, %{{[0-9]+}}) {id
// CHECK: "affine.if"
// CHECK-LABEL: sym_name = "index_switch"
// CHECK: "air.wait_all"(%{{[0-9]+}}, %{{[0-9]+}}) {id
// CHECK: "scf.index_switch"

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
