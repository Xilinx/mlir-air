//===- copy_loaded_stores.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

#map = affine_map<(d0) -> (d0)>

// A loaded value stored unchanged goes through a linalg.copy, and the store
// loses `restrict`. A computed value is stored as is.

// CHECK-LABEL: func.func @store_loaded
// CHECK: %[[T:.*]] = bufferization.to_tensor %{{.*}} restrict
// CHECK: %[[E:.*]] = tensor.empty() : tensor<64xf32>
// CHECK: %[[C:.*]] = linalg.copy ins(%[[T]] : tensor<64xf32>) outs(%[[E]] : tensor<64xf32>)
// CHECK: bufferization.materialize_in_destination %[[C]] in writable %{{.*}}
// CHECK: %[[D:.*]] = linalg.generic
// CHECK: bufferization.materialize_in_destination %[[D]] in writable %{{.*}}
func.func @store_loaded(%src: memref<64xf32>, %dst: memref<64xf32>, %dst2: memref<64xf32>) {
  %t = bufferization.to_tensor %src restrict : memref<64xf32> to tensor<64xf32>
  bufferization.materialize_in_destination %t in restrict writable %dst : (tensor<64xf32>, memref<64xf32>) -> ()
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %d in writable %dst2 : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.copy_loaded_stores %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A dynamically shaped loaded value is stored as is.

// CHECK-LABEL: func.func @dynamic_shape
// CHECK-NOT: linalg.copy
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable
func.func @dynamic_shape(%src: memref<?xf32>, %dst: memref<?xf32>) {
  %t = bufferization.to_tensor %src restrict : memref<?xf32> to tensor<?xf32>
  bufferization.materialize_in_destination %t in writable %dst : (tensor<?xf32>, memref<?xf32>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.copy_loaded_stores %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
