//===- air_herd_rounding_mode.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" | FileCheck %s

// A herd's rounding_mode goes onto every core of the herd.

// CHECK-LABEL: aie.device(npu2)
// CHECK-COUNT-2: } {{{.*}}air.herd_name = "floor"{{.*}}rounding_mode = 0 : i32

module {
  func.func @rounding() {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) {
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        air.herd @floor tile (%tx, %ty) in (%sx=%c2_s, %sy=%c1_s)
            attributes {rounding_mode = 0 : i32} {
          %b = memref.alloc() : memref<16xbf16, 2>
          memref.dealloc %b : memref<16xbf16, 2>
        }
      }
    }
    return
  }
}
