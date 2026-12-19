//===- forward_writes.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter %s | FileCheck %s

func.func private @use(memref<2x4xf32>)

// A read through another view of the elements a write wrote takes the written
// vector; the write, now unread, goes.
// CHECK-LABEL: @through_collapse
// CHECK-SAME: (%[[W:.*]]: vector<2x4xf32>)
// CHECK-NOT: vector.transfer
// CHECK: %[[V:.*]] = vector.shape_cast %[[W]] : vector<2x4xf32> to vector<8xf32>
// CHECK: return %[[V]]
func.func @through_collapse(%w: vector<2x4xf32>) -> vector<8xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x4xf32>
  vector.transfer_write %w, %a[%c0, %c0] {in_bounds = [true, true]} : vector<2x4xf32>, memref<2x4xf32>
  %f = memref.collapse_shape %a [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  %r = vector.transfer_read %f[%c0], %p {in_bounds = [true]} : memref<8xf32>, vector<8xf32>
  return %r : vector<8xf32>
}

// The second row, written through a subview and read through the allocation.
// CHECK-LABEL: @through_subview
// CHECK-SAME: (%[[W:.*]]: vector<4xf32>)
// CHECK-NOT: vector.transfer
// CHECK: return %[[W]]
func.func @through_subview(%w: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x4xf32>
  %s = memref.subview %a[1, 0] [1, 4] [1, 1] : memref<2x4xf32> to memref<4xf32, strided<[1], offset: 4>>
  vector.transfer_write %w, %s[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32, strided<[1], offset: 4>>
  %r = vector.transfer_read %a[%c1, %c0], %p {in_bounds = [true]} : memref<2x4xf32>, vector<4xf32>
  return %r : vector<4xf32>
}

// Other elements, or only some of the written ones, are read from memory; the
// write stays for them.
// CHECK-LABEL: @other_elements
// CHECK: vector.transfer_write
// CHECK-COUNT-2: vector.transfer_read
func.func @other_elements(%w: vector<4xf32>) -> (vector<4xf32>, vector<2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x4xf32>
  vector.transfer_write %w, %a[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<2x4xf32>
  %r0 = vector.transfer_read %a[%c1, %c0], %p {in_bounds = [true]} : memref<2x4xf32>, vector<4xf32>
  %r1 = vector.transfer_read %a[%c0, %c0], %p {in_bounds = [true]} : memref<2x4xf32>, vector<2xf32>
  return %r0, %r1 : vector<4xf32>, vector<2xf32>
}

// A later write to the allocation, through any view, or an op that may write
// it, stops the forwarding; a write to another allocation does not.
// CHECK-LABEL: @write_between
// CHECK-SAME: (%[[W0:.*]]: vector<8xf32>, %[[W1:.*]]: vector<4xf32>, %{{.*}}: vector<8xf32>)
// CHECK: vector.transfer_write %[[W0]]
// CHECK: vector.transfer_write %[[W1]]
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write %[[W0]]
// CHECK: call @use
// CHECK: vector.transfer_read
// CHECK: %[[V:.*]] = vector.shape_cast %[[W0]]
// CHECK: return {{.*}}, {{.*}}, %[[V]]
func.func @write_between(%w0: vector<8xf32>, %w1: vector<4xf32>, %w2: vector<8xf32>) -> (vector<2x4xf32>, vector<2x4xf32>, vector<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2x4xf32>
  %f = memref.collapse_shape %a [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  vector.transfer_write %w0, %f[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32>
  vector.transfer_write %w1, %a[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<2x4xf32>
  %r0 = vector.transfer_read %a[%c0, %c0], %p {in_bounds = [true, true]} : memref<2x4xf32>, vector<2x4xf32>
  vector.transfer_write %w0, %f[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32>
  func.call @use(%a) : (memref<2x4xf32>) -> ()
  %r1 = vector.transfer_read %a[%c0, %c0], %p {in_bounds = [true, true]} : memref<2x4xf32>, vector<2x4xf32>
  %b = memref.alloc() : memref<2x4xf32>
  %g = memref.collapse_shape %b [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  vector.transfer_write %w0, %g[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32>
  vector.transfer_write %w2, %f[%c0] {in_bounds = [true]} : vector<8xf32>, memref<8xf32>
  %r2 = vector.transfer_read %b[%c0, %c0], %p {in_bounds = [true, true]} : memref<2x4xf32>, vector<2x4xf32>
  return %r0, %r1, %r2 : vector<2x4xf32>, vector<2x4xf32>, vector<2x4xf32>
}

// A write in another block is not forwarded.
// CHECK-LABEL: @other_block
// CHECK: scf.if
// CHECK: vector.transfer_write
// CHECK: vector.transfer_read
func.func @other_block(%c: i1, %w: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<4xf32>
  scf.if %c {
    vector.transfer_write %w, %a[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
  }
  %r = vector.transfer_read %a[%c0], %p {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
  return %r : vector<4xf32>
}

// Writes to an allocation only a dealloc and views use go; a function
// argument's stay.
// CHECK-LABEL: @unread
// CHECK-SAME: (%[[M:.*]]: memref<4xf32>
// CHECK-NOT: vector.transfer_write
// CHECK: vector.transfer_write {{.*}}, %[[M]]
// CHECK-NOT: vector.transfer_write
func.func @unread(%m: memref<4xf32>, %w: vector<4xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<2x4xf32>
  %s = memref.subview %a[1, 0] [1, 4] [1, 1] : memref<2x4xf32> to memref<4xf32, strided<[1], offset: 4>>
  vector.transfer_write %w, %s[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32, strided<[1], offset: 4>>
  vector.transfer_write %w, %a[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<2x4xf32>
  vector.transfer_write %w, %m[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
  memref.dealloc %a : memref<2x4xf32>
  return
}

// A write before a loop or branch reaches a read in its body when nothing in
// the loop or branch may write the allocation: a value kept in a buffer
// across a loop stays in registers, and the allocation goes.
// CHECK-LABEL: @into_loop
// CHECK-SAME: (%[[W:.*]]: vector<4xf32>, %[[M:.*]]: memref<4xf32>, %{{.*}}: i1)
// CHECK-NOT: vector.transfer_write
// CHECK: scf.for
// CHECK: scf.if
// CHECK-NOT: vector.transfer_read
// CHECK: vector.transfer_write %[[W]], %[[M]]
// CHECK-NOT: vector.transfer
func.func @into_loop(%w: vector<4xf32>, %m: memref<4xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<4xf32>
  vector.transfer_write %w, %a[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    scf.if %c {
      %r = vector.transfer_read %a[%c0], %p {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
      vector.transfer_write %r, %m[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
    }
  }
  return
}

// A loop that writes the allocation anywhere, even after the read, keeps the
// read: a later iteration reads what an earlier one wrote.
// CHECK-LABEL: @loop_writes
// CHECK: scf.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
func.func @loop_writes(%w: vector<4xf32>, %m: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %p = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<4xf32>
  vector.transfer_write %w, %a[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    %r = vector.transfer_read %a[%c0], %p {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
    %s = arith.addf %r, %r : vector<4xf32>
    vector.transfer_write %s, %m[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
    vector.transfer_write %s, %a[%c0] {in_bounds = [true]} : vector<4xf32>, memref<4xf32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.eliminate_redundant_vector_transfers %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
