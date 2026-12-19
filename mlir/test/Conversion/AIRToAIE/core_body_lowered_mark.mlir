//===- core_body_lowered_mark.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 test-patterns=to-aie-mlir" | FileCheck %s
// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 test-patterns=to-aie-mlir,after-clone-memcpys" | FileCheck %s

// Pipelines that stop early print the cores without the pass's internal mark.
// CHECK: aie.core
// CHECK-NOT: air.core_body_lowered

func.func @one_core() {
  %c1 = arith.constant 1 : index
  air.launch (%a) in (%n=%c1) {
    air.segment @seg {
      %c1s = arith.constant 1 : index
      air.herd @h tile (%tx, %ty) in (%sx=%c1s, %sy=%c1s) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %buf = memref.alloc() : memref<8xi32, 2>
        memref.dealloc %buf : memref<8xi32, 2>
      }
    }
  }
  return
}
