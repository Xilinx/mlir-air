//===- air_override_memref_memory_space_func_l1.mlir -----------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-override-memref-memory-space="scope=func memory-space=2" | FileCheck %s

// A function's buffers moved to L1 (a function a core calls): an L2 buffer
// moves too, as in a herd; an L1 one stays.

// CHECK-LABEL: func.func @helper
// CHECK: memref.alloc() : memref<32xf32, 2 : i32>
// CHECK: memref.alloc() : memref<32xf32, 2 : i32>
// CHECK: memref.alloc() : memref<16xf32, 2 : i32>

func.func @helper(%v: f32) {
  %i = arith.constant 0 : index
  %a = memref.alloc() : memref<32xf32, 1 : i32>
  %b = memref.alloc() : memref<32xf32>
  %c = memref.alloc() : memref<16xf32, 2 : i32>
  memref.store %v, %a[%i] : memref<32xf32, 1 : i32>
  memref.store %v, %b[%i] : memref<32xf32>
  memref.store %v, %c[%i] : memref<16xf32, 2 : i32>
  return
}
