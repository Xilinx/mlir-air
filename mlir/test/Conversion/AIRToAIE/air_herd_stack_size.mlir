//===- air_herd_stack_size.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="stack-size=4096" | FileCheck %s

// A herd's `stack_size` sizes its cores; a herd without one takes the
// option's.

// CHECK-DAG: air.herd_name = "big", {{.*}}stack_size = 8192 : i32}
// CHECK-DAG: air.herd_name = "small", {{.*}}stack_size = 4096 : i32}
func.func @two_herds() {
  %c1 = arith.constant 1 : index
  air.herd @big tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {stack_size = 8192 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
    %a = memref.alloc() : memref<16xi32, 2>
    func.call @k(%a) : (memref<16xi32, 2>) -> ()
  }
  air.herd @small tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {x_loc = 1 : i64, y_loc = 2 : i64} {
    %a = memref.alloc() : memref<16xi32, 2>
    func.call @k(%a) : (memref<16xi32, 2>) -> ()
  }
  return
}
func.func private @k(memref<16xi32, 2>)
