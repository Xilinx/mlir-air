//===- sink_views_into.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

// An accumulator group's view at a run-time offset, and a cast of it, used
// only in a loop: both move into the loop, which then uses the buffer and the
// offset. A view also used after the loop stays, and the loop gets a copy.

// CHECK-LABEL: func.func @group_view
// CHECK: %[[KEPT:.*]] = memref.reinterpret_cast %{{.*}} to offset: [0]
// CHECK: scf.for
// CHECK-DAG: %[[V:.*]] = memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}]
// CHECK-DAG: memref.cast %[[V]]
// CHECK-DAG: %[[K2:.*]] = memref.reinterpret_cast %{{.*}} to offset: [0]
// CHECK: memref.store %{{.*}}, %[[K2]]
// CHECK: memref.load %[[KEPT]]
func.func @group_view(%acc: memref<1024xf32>, %g: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %off = arith.muli %g, %c64 : index
  %v = memref.reinterpret_cast %acc to offset: [%off], sizes: [64], strides: [1] : memref<1024xf32> to memref<64xf32, strided<[1], offset: ?>>
  %vc = memref.cast %v : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
  %k = memref.reinterpret_cast %acc to offset: [0], sizes: [64], strides: [1] : memref<1024xf32> to memref<64xf32, strided<[1]>>
  %z = arith.constant 0.0 : f32
  scf.for %i = %c0 to %c4 step %c1 {
    memref.store %z, %vc[%i] : memref<?xf32, strided<[1], offset: ?>>
    memref.store %z, %k[%i] : memref<64xf32, strided<[1]>>
  }
  %r = memref.load %k[%c0] : memref<64xf32, strided<[1]>>
  return %r : f32
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %l = transform.structured.match ops{["scf.for"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.air.sink_views_into %l : !transform.any_op
    transform.yield
  }
}
