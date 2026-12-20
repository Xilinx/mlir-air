//===- through_views.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

// Two accumulators, each a contiguous half of one allocation read and
// written through views: each pair is hoisted, the other half being a
// disjoint access.

// CHECK-LABEL: @halves
// CHECK-COUNT-2: vector.transfer_read
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (vector<64xf32>, vector<64xf32>)
// CHECK-NOT: vector.transfer
// CHECK: scf.yield
// CHECK-COUNT-2: vector.transfer_write
func.func @halves(%x: vector<64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x8x8xf32>
  %s0 = memref.subview %a[0, 0, 0] [1, 8, 8] [1, 1, 1] : memref<2x8x8xf32> to memref<8x8xf32, strided<[8, 1]>>
  %f0 = memref.collapse_shape %s0 [[0, 1]] : memref<8x8xf32, strided<[8, 1]>> into memref<64xf32, strided<[1]>>
  %s1 = memref.subview %a[1, 0, 0] [1, 8, 8] [1, 1, 1] : memref<2x8x8xf32> to memref<8x8xf32, strided<[8, 1], offset: 64>>
  %f1 = memref.collapse_shape %s1 [[0, 1]] : memref<8x8xf32, strided<[8, 1], offset: 64>> into memref<64xf32, strided<[1], offset: 64>>
  scf.for %i = %c0 to %c8 step %c1 {
    %r0 = vector.transfer_read %f0[%c0], %p {in_bounds = [true]} : memref<64xf32, strided<[1]>>, vector<64xf32>
    %v0 = arith.addf %r0, %x : vector<64xf32>
    vector.transfer_write %v0, %f0[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, strided<[1]>>
    %r1 = vector.transfer_read %f1[%c0], %p {in_bounds = [true]} : memref<64xf32, strided<[1], offset: 64>>, vector<64xf32>
    %v1 = arith.mulf %r1, %x : vector<64xf32>
    vector.transfer_write %v1, %f1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, strided<[1], offset: 64>>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----


// The pair stays in the loop when another access to the allocation in the
// loop overlaps it, is not a vector transfer of a contiguous run, or when the
// read and the write are not of one contiguous run.

// CHECK-LABEL: @overlapping_read
// CHECK: scf.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: vector.transfer_read
func.func @overlapping_read(%x: vector<64xf32>, %y: vector<8xf32>) -> vector<8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c60 = arith.constant 60 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x64xf32>
  %f = memref.collapse_shape %a [[0, 1]] : memref<2x64xf32> into memref<128xf32>
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %y) -> (vector<8xf32>) {
    %r0 = vector.transfer_read %a[%c0, %c0], %p {in_bounds = [true]} : memref<2x64xf32>, vector<64xf32>
    %v0 = arith.addf %r0, %x : vector<64xf32>
    vector.transfer_write %v0, %a[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<2x64xf32>
    %o = vector.transfer_read %f[%c60], %p {in_bounds = [true]} : memref<128xf32>, vector<8xf32>
    scf.yield %o : vector<8xf32>
  }
  return %r : vector<8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}


// -----

// CHECK-LABEL: @other_use
// CHECK: scf.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
func.func private @use(memref<2x64xf32>)
func.func @other_use(%x: vector<64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x64xf32>
  %f = memref.collapse_shape %a [[0, 1]] : memref<2x64xf32> into memref<128xf32>
  scf.for %i = %c0 to %c8 step %c1 {
    %r0 = vector.transfer_read %f[%c0], %p {in_bounds = [true]} : memref<128xf32>, vector<64xf32>
    %v0 = arith.addf %r0, %x : vector<64xf32>
    vector.transfer_write %v0, %f[%c0] {in_bounds = [true]} : vector<64xf32>, memref<128xf32>
    func.call @use(%a) : (memref<2x64xf32>) -> ()
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} attributes{sym_name = "other_use"} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}


// -----

// CHECK-LABEL: @not_contiguous
// CHECK: scf.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
func.func @not_contiguous(%x: vector<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<8x8xf32>
  %s = memref.subview %a[0, 0] [2, 4] [1, 1] : memref<8x8xf32> to memref<2x4xf32, strided<[8, 1]>>
  scf.for %i = %c0 to %c8 step %c1 {
    %r0 = vector.transfer_read %s[%c0, %c0], %p {in_bounds = [true, true]} : memref<2x4xf32, strided<[8, 1]>>, vector<2x4xf32>
    %v0 = arith.addf %r0, %x : vector<2x4xf32>
    vector.transfer_write %v0, %s[%c0, %c0] {in_bounds = [true, true]} : vector<2x4xf32>, memref<2x4xf32, strided<[8, 1]>>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A 2x4 block of an 4x8 view is two runs, not one: the read of the second
// row's first elements overlaps it.

// CHECK-LABEL: @two_rows
// CHECK: scf.for {{.*}} -> (vector<4xf32>) {
// CHECK-NEXT: vector.transfer_read {{.*}} vector<2x4xf32>
func.func @two_rows(%x: vector<2x4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant 0.0 : f32
  %z = arith.constant dense<0.0> : vector<4xf32>
  %a = memref.alloc() : memref<32xf32>
  %e = memref.expand_shape %a [[0, 1]] output_shape [4, 8] : memref<32xf32> into memref<4x8xf32>
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %z) -> (vector<4xf32>) {
    %r0 = vector.transfer_read %e[%c0, %c0], %p {in_bounds = [true, true]} : memref<4x8xf32>, vector<2x4xf32>
    %v0 = arith.addf %r0, %x : vector<2x4xf32>
    vector.transfer_write %v0, %e[%c0, %c0] {in_bounds = [true, true]} : vector<2x4xf32>, memref<4x8xf32>
    %o = vector.transfer_read %a[%c8], %p {in_bounds = [true]} : memref<32xf32>, vector<4xf32>
    scf.yield %o : vector<4xf32>
  }
  return %r : vector<4xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A memref of vectors, and a scalable vector, are not taken as contiguous
// runs of scalars: neither pair is hoisted.

// CHECK-LABEL: @vector_elements
// CHECK: scf.for {{.*}} {
// CHECK-NEXT: vector.transfer_read
func.func @vector_elements(%x: vector<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant dense<0.0> : vector<4xf32>
  %a = memref.alloc() : memref<8xvector<4xf32>>
  %s = memref.subview %a[0] [4] [1] : memref<8xvector<4xf32>> to memref<4xvector<4xf32>, strided<[1]>>
  scf.for %i = %c0 to %c8 step %c1 {
    %r0 = vector.transfer_read %s[%c0], %p {in_bounds = [true]} : memref<4xvector<4xf32>, strided<[1]>>, vector<4x4xf32>
    %v0 = arith.addf %r0, %x : vector<4x4xf32>
    vector.transfer_write %v0, %s[%c0] {in_bounds = [true]} : vector<4x4xf32>, memref<4xvector<4xf32>, strided<[1]>>
  }
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}


// -----

// CHECK-LABEL: @scalable
// CHECK: scf.for {{.*}} -> (vector<4xf32>) {
// CHECK-NEXT: vector.transfer_read {{.*}} vector<[4]xf32>
func.func @scalable(%x: vector<[4]xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %p = arith.constant 0.0 : f32
  %z = arith.constant dense<0.0> : vector<4xf32>
  %a = memref.alloc() : memref<64xf32>
  %s = memref.subview %a[0] [32] [1] : memref<64xf32> to memref<32xf32, strided<[1]>>
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %z) -> (vector<4xf32>) {
    %r0 = vector.transfer_read %s[%c0], %p {in_bounds = [true]} : memref<32xf32, strided<[1]>>, vector<[4]xf32>
    %v0 = arith.addf %r0, %x : vector<[4]xf32>
    vector.transfer_write %v0, %s[%c0] {in_bounds = [true]} : vector<[4]xf32>, memref<32xf32, strided<[1]>>
    %o = vector.transfer_read %a[%c4], %p {in_bounds = [true]} : memref<64xf32>, vector<4xf32>
    scf.yield %o : vector<4xf32>
  }
  return %r : vector<4xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}


// -----

// An accumulator group's 8x8 blocks through one view at a run-time offset
// (the group), at indices the outer loop sets: the loop reaches the allocation
// only through that view, so its blocks are compared there; both pairs are
// hoisted.

// CHECK-LABEL: @group_blocks
// CHECK: scf.for
// CHECK-COUNT-2: vector.transfer_read
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (vector<1x1x8x8xf32>, vector<1x1x8x8xf32>)
// CHECK-NOT: vector.transfer
// CHECK: scf.yield
// CHECK-COUNT-2: vector.transfer_write
func.func @group_blocks(%x: vector<1x1x8x8xf32>, %g: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c256 = arith.constant 256 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<1024xf32>
  %off = arith.muli %g, %c256 : index
  %v = memref.reinterpret_cast %a to offset: [%off], sizes: [4, 2, 8, 8], strides: [128, 64, 8, 1] : memref<1024xf32> to memref<4x2x8x8xf32, strided<[128, 64, 8, 1], offset: ?>>
  scf.for %j = %c0 to %c4 step %c2 {
    %j1 = arith.addi %j, %c1 : index
    scf.for %i = %c0 to %c8 step %c1 {
      %r0 = vector.transfer_read %v[%j, %c0, %c0, %c0], %p {in_bounds = [true, true, true, true]} : memref<4x2x8x8xf32, strided<[128, 64, 8, 1], offset: ?>>, vector<1x1x8x8xf32>
      %s0 = arith.addf %r0, %x : vector<1x1x8x8xf32>
      vector.transfer_write %s0, %v[%j, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x8x8xf32>, memref<4x2x8x8xf32, strided<[128, 64, 8, 1], offset: ?>>
      %r1 = vector.transfer_read %v[%j1, %c0, %c0, %c0], %p {in_bounds = [true, true, true, true]} : memref<4x2x8x8xf32, strided<[128, 64, 8, 1], offset: ?>>, vector<1x1x8x8xf32>
      %s1 = arith.addf %r1, %x : vector<1x1x8x8xf32>
      vector.transfer_write %s1, %v[%j1, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x8x8xf32>, memref<4x2x8x8xf32, strided<[128, 64, 8, 1], offset: ?>>
    } {inner}
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %l = transform.structured.match ops{["scf.for"]} attributes{inner} in %arg1 : (!transform.any_op) -> !transform.any_op
    %n = transform.air.hoist_loop_invariant_transfers %f, %l : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}
