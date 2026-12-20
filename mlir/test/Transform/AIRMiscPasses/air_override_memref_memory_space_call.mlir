//===- air_override_memref_memory_space_call.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-override-memref-memory-space="scope=func memory-space=1" | FileCheck %s

// A buffer passed to a function as an unranked memref of the default memory
// space (the function's parameter type): once the buffer moves to memory
// space 1, the cast to the unranked type takes it through a memory space cast,
// and the call keeps its type.

// CHECK-LABEL: func.func @caller
// CHECK: %[[A:.*]] = memref.alloc() : memref<128xf32, 1 : i32>
// CHECK: %[[S:.*]] = memref.memory_space_cast %[[A]] : memref<128xf32, 1 : i32> to memref<128xf32>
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
