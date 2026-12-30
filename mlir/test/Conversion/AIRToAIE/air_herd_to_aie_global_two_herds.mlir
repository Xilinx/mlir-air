//===- air_herd_to_aie_global_two_herds.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// Two herds on one core read a constant L1 global: the core holds one buffer
// for it, which both read.

// CHECK-LABEL: aie.device
// CHECK: %[[B:.*]] = aie.buffer(%{{.*}}) {sym_name = "lut_0_2"} : memref<16xf32, 2> = dense<2.500000e-01>
// CHECK-NOT: sym_name = "lut_0_2
// CHECK: aie.core
// CHECK: vector.transfer_read %[[B]]
// CHECK: vector.transfer_read %[[B]]
module {
  memref.global "private" constant @lut : memref<16xf32, 2> = dense<0.25> alignment = 64
  func.func @foo() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h0 tile (%tx, %ty) in (%hx=%c1_0, %hy=%c1_0) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %f0 = arith.constant 0.0 : f32
          %t = memref.get_global @lut : memref<16xf32, 2>
          %out = memref.alloc() : memref<16xf32, 2>
          %v = vector.transfer_read %t[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          vector.transfer_write %v, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          memref.dealloc %out : memref<16xf32, 2>
        }
        air.herd @h1 tile (%tx, %ty) in (%hx=%c1_0, %hy=%c1_0) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %f0 = arith.constant 0.0 : f32
          %t = memref.get_global @lut : memref<16xf32, 2>
          %out = memref.alloc() : memref<16xf32, 2>
          %v = vector.transfer_read %t[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          %w = arith.addf %v, %v : vector<16xf32>
          vector.transfer_write %w, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          memref.dealloc %out : memref<16xf32, 2>
        }
      }
    }
    return
  }
}
