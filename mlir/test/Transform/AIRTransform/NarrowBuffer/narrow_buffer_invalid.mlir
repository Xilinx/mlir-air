//===- narrow_buffer_invalid.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file -verify-diagnostics %s

// A user that is not a transfer, a view or a dealloc.

func.func @fill_user(%x: vector<16xf32>) {
  %c0 = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  linalg.fill ins(%z : f32) outs(%buf : memref<16xf32>)
  vector.transfer_write %x, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The unsupported user is found through a view.

func.func @user_of_view() {
  %buf = memref.alloc() : memref<4x16xf32>
  %v = memref.collapse_shape %buf [[0, 1]] : memref<4x16xf32> into memref<64xf32>
  %o = memref.alloc() : memref<64xf32>
  // expected-note @below {{this user}}
  memref.copy %v, %o : memref<64xf32> to memref<64xf32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} filter_result_type = memref<4x16xf32> in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A masked read.

func.func @masked_read(%m: vector<16xi1>) -> vector<16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  %r = vector.transfer_read %buf[%c0], %p, %m {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Not wider than the requested type.

func.func @same_width() {
  %buf = memref.alloc() : memref<16xf16>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{target is not a float buffer wider than 'bf16'}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// An integer buffer.

func.func @int_buffer() {
  %buf = memref.alloc() : memref<16xi32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{target is not a float buffer wider than 'bf16'}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// elem_type is not a float type.

func.func @int_elem_type() {
  %buf = memref.alloc() : memref<16xf32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{elem_type must be a float type}}
    %n = transform.air.narrow_buffer %a elem_type = i16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A target that is not a memref.alloc.

func.func @not_alloc() {
  %buf = memref.alloca() : memref<16xf32>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloca"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{expects memref.alloc targets}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A read that may go out of bounds, whose padding bf16 cannot represent.

func.func @inexact_padding(%i: index) -> vector<16xf32> {
  %tenth = arith.constant 0.1 : f32
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  %r = vector.transfer_read %buf[%i], %tenth : memref<16xf32>, vector<16xf32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A read that may go out of bounds, whose padding is not a constant.

func.func @variable_padding(%i: index, %p: f32) -> vector<16xf32> {
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  %r = vector.transfer_read %buf[%i], %p : memref<16xf32>, vector<16xf32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A write inside vector.mask, with no mask operand of its own.

func.func @in_vector_mask(%m: vector<16xi1>, %x: vector<16xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  vector.mask %m { vector.transfer_write %x, %buf[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32> } : vector<16xi1>
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A read inside vector.mask.

func.func @read_in_vector_mask(%m: vector<16xi1>) -> vector<16xf32> {
  %c0 = arith.constant 0 : index
  %p = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<16xf32>
  // expected-note @below {{this user}}
  %r = vector.mask %m { vector.transfer_read %buf[%c0], %p {in_bounds = [true]} : memref<16xf32>, vector<16xf32> } : vector<16xi1> -> vector<16xf32>
  return %r : vector<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %a = transform.structured.match ops{["memref.alloc"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cannot narrow a user of the buffer}}
    %n = transform.air.narrow_buffer %a elem_type = bf16 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
