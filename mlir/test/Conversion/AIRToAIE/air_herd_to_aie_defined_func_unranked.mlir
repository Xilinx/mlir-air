//===- air_herd_to_aie_defined_func_unranked.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A herd calling a function that takes an L1 buffer as an unranked memref and
// views it at a run-time offset: the clone's argument and the view inside it
// both go to the default memory space.

// CHECK: aie.device
// CHECK: func.func private @tile_body(%[[A:.*]]: memref<*xi32>, %{{.*}}: index)
// CHECK: memref.reinterpret_cast %[[A]] to offset: [%{{.*}}], sizes: [16], strides: [1] : memref<*xi32> to memref<16xi32, strided<[1], offset: ?>>
module {
  func.func @foo() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c1_0) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c16 = arith.constant 16 : index
          %buf = memref.alloc() : memref<64xi32, 2>
          %u = memref.cast %buf : memref<64xi32, 2> to memref<*xi32, 2>
          func.call @tile_body(%u, %c16) : (memref<*xi32, 2>, index) -> ()
        }
      }
    }
    return
  }
  func.func private @tile_body(%a: memref<*xi32, 2>, %off: index) {
    %c0 = arith.constant 0 : index
    %p = arith.constant 7 : i32
    %v = memref.reinterpret_cast %a to offset: [%off], sizes: [16], strides: [1] : memref<*xi32, 2> to memref<16xi32, strided<[1], offset: ?>, 2>
    %s = vector.broadcast %p : i32 to vector<16xi32>
    vector.transfer_write %s, %v[%c0] {in_bounds = [true]} : vector<16xi32>, memref<16xi32, strided<[1], offset: ?>, 2>
    return
  }
}
