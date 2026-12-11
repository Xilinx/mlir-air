//===- refill_tensor_copies.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

// Two copies of one zero tensor: each becomes a fill of its own empty tensor.
// The original fill stays; canonicalization removes it.

// CHECK-LABEL: func.func @two_copies
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: %[[Z:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: linalg.fill ins(%[[Z]] : f32) outs(%{{.*}} : tensor<16x16xf32>)
// CHECK: %[[E1:.*]] = tensor.empty() : tensor<16x16xf32>
// CHECK: %[[A:.*]] = linalg.fill ins(%[[Z]] : f32) outs(%[[E1]] : tensor<16x16xf32>)
// CHECK: %[[E2:.*]] = tensor.empty() : tensor<16x16xf32>
// CHECK: %[[B:.*]] = linalg.fill ins(%[[Z]] : f32) outs(%[[E2]] : tensor<16x16xf32>)
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: return %[[A]], %[[B]]
func.func @two_copies() -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<16x16xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  %a = bufferization.alloc_tensor() copy(%f) : tensor<16x16xf32>
  %b = bufferization.alloc_tensor() copy(%f) : tensor<16x16xf32>
  return %a, %b : tensor<16x16xf32>, tensor<16x16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.refill_tensor_copies %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Loop-carried accumulators started from copies of one fill; the fill value
// (here bf16 1.5) is kept. After canonicalization, each linalg.pack of an
// accumulator folds into a fill of its own packed tensor.

// CHECK-LABEL: func.func @accumulators
// CHECK-NOT: bufferization.alloc_tensor
// CHECK-NOT: linalg.pack
// CHECK: %[[V:.*]] = arith.constant 1.500000e+00 : bf16
// CHECK: %[[P0:.*]] = linalg.fill ins(%[[V]] : bf16) outs(%{{.*}} : tensor<2x4x8x8xbf16>)
// CHECK: %[[P1:.*]] = linalg.fill ins(%[[V]] : bf16) outs(%{{.*}} : tensor<2x4x8x8xbf16>)
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[P0]], %{{.*}} = %[[P1]])
func.func @accumulators(%n: index) -> (tensor<2x4x8x8xbf16>, tensor<2x4x8x8xbf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %v = arith.constant 1.5 : bf16
  %e = tensor.empty() : tensor<16x32xbf16>
  %f = linalg.fill ins(%v : bf16) outs(%e : tensor<16x32xbf16>) -> tensor<16x32xbf16>
  %a = bufferization.alloc_tensor() copy(%f) : tensor<16x32xbf16>
  %b = bufferization.alloc_tensor() copy(%f) : tensor<16x32xbf16>
  %pe0 = tensor.empty() : tensor<2x4x8x8xbf16>
  %pa = linalg.pack %a inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %pe0 : tensor<16x32xbf16> -> tensor<2x4x8x8xbf16>
  %pe1 = tensor.empty() : tensor<2x4x8x8xbf16>
  %pb = linalg.pack %b inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %pe1 : tensor<16x32xbf16> -> tensor<2x4x8x8xbf16>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %pa, %y = %pb) -> (tensor<2x4x8x8xbf16>, tensor<2x4x8x8xbf16>) {
    scf.yield %y, %x : tensor<2x4x8x8xbf16>, tensor<2x4x8x8xbf16>
  }
  return %r#0, %r#1 : tensor<2x4x8x8xbf16>, tensor<2x4x8x8xbf16>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.refill_tensor_copies %f : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %r {
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Left alone: a copy of a value that is not a fill, a copy with a memory
// space, a copy with a size hint, and a copy of a fill whose destination is
// not a tensor.empty.

// CHECK-LABEL: func.func @kept
// CHECK: bufferization.alloc_tensor() copy(%arg0) : tensor<8xf32>
// CHECK: bufferization.alloc_tensor() copy(%{{.*}}) <{memory_space = 2 : i32}> : tensor<8xf32>
// CHECK: bufferization.alloc_tensor() copy(%{{.*}}) size_hint
// CHECK: bufferization.alloc_tensor() copy(%{{.*}}) : tensor<8xf32>
func.func @kept(%t: tensor<8xf32>, %d: tensor<8xf32>, %h: index) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<8xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
  %g = linalg.fill ins(%z : f32) outs(%d : tensor<8xf32>) -> tensor<8xf32>
  %a = bufferization.alloc_tensor() copy(%t) : tensor<8xf32>
  %b = bufferization.alloc_tensor() copy(%f) <{memory_space = 2 : i32}> : tensor<8xf32>
  %c = bufferization.alloc_tensor() copy(%f) size_hint = %h : tensor<8xf32>
  %k = bufferization.alloc_tensor() copy(%g) : tensor<8xf32>
  return %a, %b, %c, %k : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.refill_tensor_copies %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A dynamically shaped fill: the new empty tensor keeps the dynamic size.

// CHECK-LABEL: func.func @dynamic
// CHECK-SAME: (%[[N:.*]]: index)
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: linalg.fill
// CHECK: %[[E:.*]] = tensor.empty(%[[N]]) : tensor<?x8xf32>
// CHECK: %[[F:.*]] = linalg.fill ins(%{{.*}} : f32) outs(%[[E]] : tensor<?x8xf32>)
// CHECK: return %[[F]]
func.func @dynamic(%n: index) -> tensor<?x8xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty(%n) : tensor<?x8xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<?x8xf32>) -> tensor<?x8xf32>
  %a = bufferization.alloc_tensor() copy(%f) : tensor<?x8xf32>
  return %a : tensor<?x8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.refill_tensor_copies %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A target that is itself such a copy is kept, and the returned handle still
// refers to it.

// CHECK-LABEL: func.func @copy_as_target
// CHECK: bufferization.alloc_tensor() copy(%{{.*}}) {still_here} : tensor<8xf32>
func.func @copy_as_target() -> tensor<8xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<8xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<8xf32>) -> tensor<8xf32>
  %a = bufferization.alloc_tensor() copy(%f) : tensor<8xf32>
  return %a : tensor<8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %c = transform.structured.match ops{["bufferization.alloc_tensor"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.refill_tensor_copies %c : (!transform.any_op) -> !transform.any_op
    transform.annotate %r "still_here" : !transform.any_op
    transform.yield
  }
}
