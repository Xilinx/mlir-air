//===- no_recompute_payload.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-transform='filename=%S/Inputs/no_recompute.mlir' %s | FileCheck %s
// RUN: air-opt -air-transform='filename=%S/air_transform.mlir' %s | FileCheck %s --check-prefix=PLAIN

// With no_recompute a producer is fused only into its only user, read through
// a permutation. Without it, all of these fuse.

#id1 = affine_map<(d0) -> (d0)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// The only user reads it element for element: fused either way.
// CHECK-LABEL: @permutation
// CHECK: linalg.generic
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.generic
// PLAIN-LABEL: @permutation
// PLAIN: linalg.generic
// PLAIN-NOT: linalg.generic
func.func @permutation(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  %e = tensor.empty() : tensor<8xf32>
  %m = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%a : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %0 = arith.mulf %x, %x : f32
    linalg.yield %0 : f32
  } -> tensor<8xf32>
  %r = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
      ins(%m, %b : tensor<8xf32>, tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %0 = arith.addf %x, %y : f32
    linalg.yield %0 : f32
  } -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// Read through a broadcast: fusing would compute each row value once per
// column.
// CHECK-LABEL: @broadcast
// CHECK: %[[M:.*]] = linalg.generic
// CHECK: arith.mulf
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.*}}, %[[M]] :
// CHECK-NOT: arith.mulf
// CHECK: arith.subf
// PLAIN-LABEL: @broadcast
// PLAIN: linalg.generic
// PLAIN: arith.mulf
// PLAIN: arith.subf
// PLAIN-NOT: linalg.generic
func.func @broadcast(%a: tensor<4xf32>, %x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e1 = tensor.empty() : tensor<4xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %m = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%a : tensor<4xf32>) outs(%e1 : tensor<4xf32>) {
  ^bb0(%v: f32, %o: f32):
    %0 = arith.mulf %v, %v : f32
    linalg.yield %0 : f32
  } -> tensor<4xf32>
  %s = linalg.generic {indexing_maps = [#id2, #row, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%x, %m : tensor<4x8xf32>, tensor<4xf32>) outs(%e2 : tensor<4x8xf32>) {
  ^bb0(%v: f32, %w: f32, %o: f32):
    %0 = arith.subf %v, %w : f32
    linalg.yield %0 : f32
  } -> tensor<4x8xf32>
  return %s : tensor<4x8xf32>
}

// A producer with another user stays for it.
// CHECK-LABEL: @multi_use
// CHECK: %[[M:.*]] = linalg.generic
// CHECK: arith.mulf
// CHECK: linalg.generic
// CHECK-SAME: ins(%[[M]], %{{.*}} :
// CHECK-NOT: arith.mulf
// CHECK: arith.addf
// CHECK: return %{{.*}}, %[[M]]
// PLAIN-LABEL: @multi_use
// PLAIN: linalg.generic
// PLAIN: arith.mulf
// PLAIN: linalg.generic
// PLAIN: arith.mulf
// PLAIN: arith.addf
func.func @multi_use(%a: tensor<8xf32>, %b: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %e = tensor.empty() : tensor<8xf32>
  %m = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%a : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %0 = arith.mulf %x, %x : f32
    linalg.yield %0 : f32
  } -> tensor<8xf32>
  %r = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
      ins(%m, %b : tensor<8xf32>, tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %0 = arith.addf %x, %y : f32
    linalg.yield %0 : f32
  } -> tensor<8xf32>
  return %r, %m : tensor<8xf32>, tensor<8xf32>
}

// The only user reads it transposed, still each element once: fused.
// CHECK-LABEL: @transposed
// CHECK: linalg.generic
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK-NOT: linalg.generic
// PLAIN-LABEL: @transposed
// PLAIN: linalg.generic
// PLAIN-NOT: linalg.generic
func.func @transposed(%a: tensor<8x4xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e1 = tensor.empty() : tensor<8x4xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %m = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a : tensor<8x4xf32>) outs(%e1 : tensor<8x4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %0 = arith.mulf %x, %x : f32
    linalg.yield %0 : f32
  } -> tensor<8x4xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%m, %b : tensor<8x4xf32>, tensor<4x8xf32>) outs(%e2 : tensor<4x8xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %0 = arith.addf %x, %y : f32
    linalg.yield %0 : f32
  } -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// A producer without inputs (the lane number times 4) fuses through a
// broadcast even with no_recompute: one generic is left, the index computed
// in it.
// CHECK-LABEL: @index_broadcast
// CHECK: linalg.generic
// CHECK: linalg.index
// CHECK-NOT: -> tensor<8xi32>
// CHECK: arith.shrsi
// CHECK-NOT: linalg.generic
// PLAIN-LABEL: @index_broadcast
// PLAIN: linalg.generic
// PLAIN-NOT: linalg.generic
func.func @index_broadcast(%w: tensor<16x8xi32>) -> tensor<16x8xi32> {
  %e8 = tensor.empty() : tensor<8xi32>
  %sh = linalg.generic {indexing_maps = [#id1], iterator_types = ["parallel"]}
      outs(%e8 : tensor<8xi32>) {
  ^bb0(%o: i32):
    %i = linalg.index 0 : index
    %ii = arith.index_cast %i : index to i32
    %c4 = arith.constant 4 : i32
    %m = arith.muli %ii, %c4 : i32
    linalg.yield %m : i32
  } -> tensor<8xi32>
  %e = tensor.empty() : tensor<16x8xi32>
  %r = linalg.generic {indexing_maps = [#id2, affine_map<(d0, d1) -> (d1)>, #id2],
                       iterator_types = ["parallel", "parallel"]}
      ins(%w, %sh : tensor<16x8xi32>, tensor<8xi32>) outs(%e : tensor<16x8xi32>) {
  ^bb0(%a: i32, %s: i32, %o: i32):
    %v = arith.shrsi %a, %s : i32
    linalg.yield %v : i32
  } -> tensor<16x8xi32>
  return %r : tensor<16x8xi32>
}

// A producer without inputs whose elements are a constant (a matrix of ones,
// a row sum done as a matmul) is not fused with no_recompute: the consumer
// stays a contraction, multiplying by the ones.
// CHECK-LABEL: @constant_ones
// CHECK: linalg.generic
// CHECK: linalg.yield
// CHECK: linalg.generic
// CHECK: arith.mulf
// CHECK: arith.addf
// PLAIN-LABEL: @constant_ones
func.func @constant_ones(%p: tensor<8x8xbf16>, %acc: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %e = tensor.empty() : tensor<8x8xbf16>
  %one = arith.constant 1.000000e+00 : bf16
  %ones = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]}
      outs(%e : tensor<8x8xbf16>) {
  ^bb0(%o: bf16):
    linalg.yield %one : bf16
  } -> tensor<8x8xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                        affine_map<(d0, d1, d2) -> (d2, d1)>,
                                        affine_map<(d0, d1, d2) -> (d0, d1)>],
                       iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%p, %ones : tensor<8x8xbf16>, tensor<8x8xbf16>) outs(%acc : tensor<8x8xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %x = arith.extf %a : bf16 to f32
    %y = arith.extf %b : bf16 to f32
    %m = arith.mulf %x, %y : f32
    %s = arith.addf %c, %m : f32
    linalg.yield %s : f32
  } -> tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}
