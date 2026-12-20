//===- air_override_memref_memory_space_call_transform.mlir ----*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-transform='filename=%s' | FileCheck %s

// transform.air.override_memref_memory_space on a function whose buffer it
// passes to another function as an unranked memref of the default memory
// space: the cast to the unranked type takes it through a memory space cast.

// CHECK-LABEL: func.func @caller
// CHECK: %[[A:.*]] = memref.alloc() : memref<128xf32, 2 : i32>
// CHECK: %[[S:.*]] = memref.memory_space_cast %[[A]] : memref<128xf32, 2 : i32> to memref<128xf32>
// CHECK: %[[C:.*]] = memref.cast %[[S]] : memref<128xf32> to memref<*xf32>
// CHECK: call @callee(%[[C]]) : (memref<*xf32>) -> ()

module {
  func.func private @callee(%arg0: memref<*xf32>) {
    return
  }
  func.func @caller() {
    %alloc = memref.alloc() : memref<128xf32>
    %cast = memref.cast %alloc : memref<128xf32> to memref<*xf32>
    call @callee(%cast) : (memref<*xf32>) -> ()
    return
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} attributes {sym_name = "caller"} in %arg1
      : (!transform.any_op) -> !transform.any_op
    %g = transform.air.override_memref_memory_space %f <{memory_space = 2 : i32}>
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
