//===- restrict_stores.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

#map = affine_map<(d0) -> (d0)>

// The destination is a noalias argument that nothing else accesses. The store
// is marked restrict, and empty tensor elimination then computes the result
// in the destination.

// CHECK-LABEL: func.func @sole_store
// CHECK: %[[O:.*]] = bufferization.to_tensor %{{.*}} restrict writable : memref<64xf32, strided<[1], offset: ?>> to tensor<64xf32>
// CHECK: linalg.generic {{.*}} outs(%[[O]] : tensor<64xf32>)
// CHECK: bufferization.materialize_in_destination
func.func @sole_store(%src: memref<*xf32>, %dst: memref<*xf32> {llvm.noalias}, %off: index) {
  %in = memref.reinterpret_cast %src to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %t = bufferization.to_tensor %in restrict : memref<64xf32, strided<[1], offset: ?>> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %out = memref.reinterpret_cast %dst to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %d in writable %out : (tensor<64xf32>, memref<64xf32, strided<[1], offset: ?>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.restrict_stores %f : (!transform.any_op) -> !transform.any_op
    transform.bufferization.eliminate_empty_tensors %r : !transform.any_op
    transform.yield
  }
}

// -----

#map = affine_map<(d0) -> (d0)>

// Without noalias the input may alias the destination, so the store is not
// marked.

// CHECK-LABEL: func.func @may_alias_input
// CHECK: linalg.generic {{.*}} outs(%{{.*}} : tensor<64xf32>)
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable
func.func @may_alias_input(%src: memref<*xf32>, %dst: memref<*xf32>, %off: index) {
  %in = memref.reinterpret_cast %src to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %t = bufferization.to_tensor %in restrict : memref<64xf32, strided<[1], offset: ?>> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %out = memref.reinterpret_cast %dst to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %d in writable %out : (tensor<64xf32>, memref<64xf32, strided<[1], offset: ?>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.restrict_stores %f : (!transform.any_op) -> !transform.any_op
    transform.bufferization.eliminate_empty_tensors %r : !transform.any_op
    transform.yield
  }
}

// -----

#map = affine_map<(d0) -> (d0)>

// The destination is also read (an in-place update), so the store is not
// marked, even with noalias.

// CHECK-LABEL: func.func @reads_destination
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable
func.func @reads_destination(%dst: memref<*xf32> {llvm.noalias}, %off: index) {
  %io = memref.reinterpret_cast %dst to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %t = bufferization.to_tensor %io restrict : memref<64xf32, strided<[1], offset: ?>> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %d in writable %io : (tensor<64xf32>, memref<64xf32, strided<[1], offset: ?>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.restrict_stores %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

#map = affine_map<(d0) -> (d0)>

// With min_elements, a store of fewer elements is not marked.

// CHECK-LABEL: func.func @short_store
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable
func.func @short_store(%src: memref<*xf32>, %dst: memref<*xf32> {llvm.noalias}, %off: index) {
  %in = memref.reinterpret_cast %src to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  %t = bufferization.to_tensor %in restrict : memref<64xf32, strided<[1], offset: ?>> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %out = memref.reinterpret_cast %dst to offset: [%off], sizes: [64], strides: [1] : memref<*xf32> to memref<64xf32, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %d in writable %out : (tensor<64xf32>, memref<64xf32, strided<[1], offset: ?>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.restrict_stores %f min_elements = 128 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

#map = affine_map<(d0) -> (d0)>

// The destination is a buffer allocated in the function that nothing else
// accesses, so the store is marked.

// CHECK-LABEL: func.func @allocated_destination
// CHECK: bufferization.materialize_in_destination %{{.*}} in restrict writable
func.func @allocated_destination(%t: tensor<64xf32>) {
  %buf = memref.alloc() : memref<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.negf %a : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %d in writable %buf : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.restrict_stores %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
