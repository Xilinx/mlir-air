//===- keep_attributes.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter %s | FileCheck %s

// A hoisted allocation keeps the original's discardable attributes, so that
// a transform schedule can still find it by them.
// CHECK-LABEL: @marked
// CHECK-DAG: memref.alloc() {tile_a} : memref<16xf32, 2 : i32>
// CHECK-DAG: memref.alloc() {tile_b} : memref<16xf32, 2 : i32>
// CHECK: scf.for
// CHECK-NOT: memref.alloc
func.func @marked(%x: f32, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %a = memref.alloc() {tile_a} : memref<16xf32, 2 : i32>
    %b = memref.alloc() {tile_b} : memref<16xf32, 2 : i32>
    memref.store %x, %a[%c0] : memref<16xf32, 2 : i32>
    memref.store %x, %b[%c0] : memref<16xf32, 2 : i32>
    memref.dealloc %a : memref<16xf32, 2 : i32>
    memref.dealloc %b : memref<16xf32, 2 : i32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.air.hoist_static_alloc %f : (!transform.any_op) -> ()
    transform.yield
  }
}
