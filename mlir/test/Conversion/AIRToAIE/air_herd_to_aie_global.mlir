//===- air_herd_to_aie_global.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A herd reads a constant L1 global. Each core reads the device's copy, which
// is in the default memory space, cast to the herd's.

// CHECK-LABEL: aie.device
// CHECK: aie.core
// CHECK: %[[G:.*]] = memref.get_global @lut_0 : memref<16xf32>
// CHECK: %[[C:.*]] = memref.memory_space_cast %[[G]] : memref<16xf32> to memref<16xf32, 2>
// CHECK: vector.transfer_read %[[C]]
// CHECK: aie.core
// CHECK: memref.get_global @lut_0 : memref<16xf32>
// CHECK: memref.global "private" constant @lut_0 : memref<16xf32> = dense<2.500000e-01> alignment = 64
// CHECK-NOT: memref.global "private" constant @lut_{{[0-9]+}}
// CHECK: memref.global "private" constant @lut : memref<16xf32, 2> = dense<2.500000e-01> alignment = 64
module {
  memref.global "private" constant @lut : memref<16xf32, 2> = dense<0.25> alignment = 64
  func.func @foo() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c2, %hy=%c1_0) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %f0 = arith.constant 0.0 : f32
          %t = memref.get_global @lut : memref<16xf32, 2>
          %out = memref.alloc() : memref<16xf32, 2>
          %v = vector.transfer_read %t[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          vector.transfer_write %v, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          memref.dealloc %out : memref<16xf32, 2>
        }
      }
    }
    return
  }
}
