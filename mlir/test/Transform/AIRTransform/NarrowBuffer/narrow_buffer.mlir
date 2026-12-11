//===- narrow_buffer.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

// The buffer, its view and the dealloc change type; the write truncates and
// the read extends. The memory space is kept.

// CHECK-LABEL: func.func @collapse
// CHECK: %[[B:.*]] = memref.alloc() : memref<4x16xbf16, 2 : i32>
// CHECK: %[[V:.*]] = memref.collapse_shape %[[B]] {{\[\[}}0, 1]] : memref<4x16xbf16, 2 : i32> into memref<64xbf16, 2 : i32>
// CHECK: %[[T:.*]] = arith.truncf %{{.*}} : vector<16xf32> to vector<16xbf16>
// CHECK: vector.transfer_write %[[T]], %[[V]][%{{.*}}] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2 : i32>
// CHECK: %[[R:.*]] = vector.transfer_read %[[V]][%{{.*}}], %{{.*}} {in_bounds = [true]} : memref<64xbf16, 2 : i32>, vector<16xbf16>
// CHECK: %[[E:.*]] = arith.extf %[[R]] : vector<16xbf16> to vector<16xf32>
// CHECK: memref.dealloc %[[B]] : memref<4x16xbf16, 2 : i32>
// CHECK: return %[[E]]
func.func @collapse(%x: vector<16xf32>) -> vector<16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<4x16xf32, 2 : i32>
  %v = memref.collapse_shape %buf [[0, 1]] : memref<4x16xf32, 2 : i32> into memref<64xf32, 2 : i32>
  vector.transfer_write %x, %v[%c0] {in_bounds = [true]} : vector<16xf32>, memref<64xf32, 2 : i32>
  %r = vector.transfer_read %v[%c0], %p {in_bounds = [true]} : memref<64xf32, 2 : i32>, vector<16xf32>
  memref.dealloc %buf : memref<4x16xf32, 2 : i32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A read-modify-write through a subview in a loop.

// CHECK-LABEL: func.func @subview_in_loop
// CHECK: %[[B:.*]] = memref.alloc() : memref<2x32xbf16>
// CHECK: scf.for
// CHECK:   %[[S:.*]] = memref.subview %[[B]][%{{.*}}, 0] [1, 32] [1, 1] : memref<2x32xbf16> to memref<32xbf16, strided<[1], offset: ?>>
// CHECK:   %[[R:.*]] = vector.transfer_read %[[S]]{{.*}} : memref<32xbf16, strided<[1], offset: ?>>, vector<32xbf16>
// CHECK:   %[[E:.*]] = arith.extf %[[R]] : vector<32xbf16> to vector<32xf32>
// CHECK:   %[[A:.*]] = arith.addf %[[E]]
// CHECK:   %[[T:.*]] = arith.truncf %[[A]] : vector<32xf32> to vector<32xbf16>
// CHECK:   vector.transfer_write %[[T]], %[[S]]{{.*}} : vector<32xbf16>, memref<32xbf16, strided<[1], offset: ?>>
// CHECK-NOT: memref<{{.*}}f32
// CHECK: return
func.func @subview_in_loop(%x: vector<32xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<2x32xf32>
  scf.for %i = %c0 to %c2 step %c1 {
    %s = memref.subview %buf[%i, 0] [1, 32] [1, 1] : memref<2x32xf32> to memref<32xf32, strided<[1], offset: ?>>
    %r = vector.transfer_read %s[%c0], %p {in_bounds = [true]} : memref<32xf32, strided<[1], offset: ?>>, vector<32xf32>
    %a = arith.addf %r, %x : vector<32xf32>
    vector.transfer_write %a, %s[%c0] {in_bounds = [true]} : vector<32xf32>, memref<32xf32, strided<[1], offset: ?>>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// expand_shape, cast and reinterpret_cast views, chained; 2-D vectors.

// CHECK-LABEL: func.func @views
// CHECK: %[[B:.*]] = memref.alloc() : memref<64xbf16>
// CHECK: %[[X:.*]] = memref.expand_shape %[[B]] {{\[\[}}0, 1]] output_shape [8, 8] : memref<64xbf16> into memref<8x8xbf16>
// CHECK: %[[C:.*]] = memref.cast %[[X]] : memref<8x8xbf16> to memref<?x8xbf16>
// CHECK: %[[T:.*]] = arith.truncf %{{.*}} : vector<8x8xf32> to vector<8x8xbf16>
// CHECK: vector.transfer_write %[[T]], %[[C]]{{.*}} : vector<8x8xbf16>, memref<?x8xbf16>
// CHECK: %[[RC:.*]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [4, 16], strides: [16, 1] : memref<64xbf16> to memref<4x16xbf16, strided<[16, 1]>>
// CHECK: %[[R:.*]] = vector.transfer_read %[[RC]]{{.*}} : memref<4x16xbf16, strided<[16, 1]>>, vector<4x16xbf16>
// CHECK: arith.extf %[[R]] : vector<4x16xbf16> to vector<4x16xf32>
func.func @views(%x: vector<8x8xf32>) -> vector<4x16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<64xf32>
  %e = memref.expand_shape %buf [[0, 1]] output_shape [8, 8] : memref<64xf32> into memref<8x8xf32>
  %c = memref.cast %e : memref<8x8xf32> to memref<?x8xf32>
  vector.transfer_write %x, %c[%c0, %c0] {in_bounds = [true, true]} : vector<8x8xf32>, memref<?x8xf32>
  %rc = memref.reinterpret_cast %buf to offset: [0], sizes: [4, 16], strides: [16, 1] : memref<64xf32> to memref<4x16xf32, strided<[16, 1]>>
  %r = vector.transfer_read %rc[%c0, %c0], %p {in_bounds = [true, true]} : memref<4x16xf32, strided<[16, 1]>>, vector<4x16xf32>
  return %r : vector<4x16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Two targets (f64 and f32) narrowed to f16; the result handle holds the new
// allocs. The buffer that is not a target keeps its type.

// CHECK-LABEL: func.func @several
// CHECK-DAG: %[[A:.*]] = memref.alloc() {narrowed} : memref<16xf16>
// CHECK-DAG: %[[B:.*]] = memref.alloc() {narrowed} : memref<8xf16>
// CHECK-DAG: %[[K:.*]] = memref.alloc() : memref<32xf32>
// CHECK-DAG: vector.transfer_write %{{.*}}, %[[A]]{{.*}} : vector<16xf16>, memref<16xf16>
// CHECK-DAG: vector.transfer_write %{{.*}}, %[[B]]{{.*}} : vector<8xf16>, memref<8xf16>
// CHECK-DAG: vector.transfer_write %{{.*}}, %[[K]]{{.*}} : vector<32xf32>, memref<32xf32>
func.func @several(%x: vector<16xf64>, %y: vector<8xf32>, %z: vector<32xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<16xf64>
  %b = memref.alloc() : memref<8xf32>
  %k = memref.alloc() : memref<32xf32>
  vector.transfer_write %x, %a[%c0] {in_bounds = [true]} : vector<16xf64>, memref<16xf64>
  vector.transfer_write %y, %b[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32>
  vector.transfer_write %z, %k[%c0] {in_bounds = [true]} : vector<32xf32>, memref<32xf32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} filter_result_type = memref<16xf64> in %arg1 : (!transform.any_op) -> !transform.any_op
    %b = transform.structured.match ops{["memref.alloc"]} filter_result_type = memref<8xf32> in %arg1 : (!transform.any_op) -> !transform.any_op
    %ab = transform.merge_handles %a, %b : !transform.any_op
    %n = transform.air.narrow_buffer %ab elem_type = f16 : (!transform.any_op) -> !transform.any_op
    transform.annotate %n "narrowed" : !transform.any_op
    transform.yield
  }
}

// -----

// Padding: a read that may go out of bounds keeps its padding (1.0 is exact
// in bf16); a read that is in bounds does not need it (0.1 is not exact).

// CHECK-LABEL: func.func @padding
// CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : bf16
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}], %[[ONE]] : memref<16xbf16>, vector<32xbf16>
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : bf16
// CHECK: vector.transfer_read %{{.*}}[%{{.*}}], %[[ZERO]] {in_bounds = [true]} : memref<16xbf16>, vector<8xbf16>
func.func @padding(%i: index) -> (vector<32xf32>, vector<8xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %tenth = arith.constant 0.1 : f32
  %buf = memref.alloc() : memref<16xf32>
  %a = vector.transfer_read %buf[%i], %one : memref<16xf32>, vector<32xf32>
  %b = vector.transfer_read %buf[%c0], %tenth {in_bounds = [true]} : memref<16xf32>, vector<8xf32>
  return %a, %b : vector<32xf32>, vector<8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// f8E8M0FNU has no zero: the in-bounds read, which never uses its padding,
// gets one instead.

// CHECK-LABEL: func.func @no_zero
// CHECK: %[[B:.*]] = memref.alloc() : memref<16xf8E8M0FNU>
// CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f8E8M0FNU
// CHECK: %[[R:.*]] = vector.transfer_read %[[B]][%{{.*}}], %[[ONE]] {in_bounds = [true]} : memref<16xf8E8M0FNU>, vector<16xf8E8M0FNU>
// CHECK: arith.extf %[[R]] : vector<16xf8E8M0FNU> to vector<16xf32>
func.func @no_zero() -> vector<16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<16xf32>
  %r = vector.transfer_read %buf[%c0], %p {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.narrow_buffer %a elem_type = f8E8M0FNU : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
