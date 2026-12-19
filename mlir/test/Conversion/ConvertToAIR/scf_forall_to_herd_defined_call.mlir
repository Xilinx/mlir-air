//===- scf_forall_to_herd_defined_call.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-par-to-herd %s | FileCheck %s

// A herd body calling a function the module defines (a kernel's helper kept
// out of line) needs no `link_with`; the external one it calls gives the
// herd its `link_with`.

// CHECK-LABEL: func.func @caller
// CHECK: air.herd @herd_0 {{.*}} attributes {link_with = "ext.o"}
// CHECK: call @helper
// CHECK: call @ext

func.func private @helper(%arg0: memref<4xi32, 2 : i32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  memref.store %c1, %arg0[%c0] : memref<4xi32, 2 : i32>
  return
}
func.func private @ext(memref<4xi32, 2 : i32>) attributes {link_with = "ext.o"}
func.func @caller() {
  %buf = memref.alloc() : memref<4xi32, 2 : i32>
  scf.forall (%x) in (2) {
    func.call @helper(%buf) : (memref<4xi32, 2 : i32>) -> ()
    func.call @ext(%buf) : (memref<4xi32, 2 : i32>) -> ()
  }
  return
}
