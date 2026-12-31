//===- shared_l1_reader_tile.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// Two neighbouring cores, each filling one shared L1 buffer that the other
// reads (a row-split GEMM's halves), handed over with counting tokens: each
// buffer goes in the memory of the core that only reads it, as a buffer one
// core fills for its neighbour does, so the two split between the tiles,
// whichever herd comes first.

// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[T1:.*]] = aie.tile(0, 3)
// CHECK-DAG: aie.buffer(%[[T0]]) {sym_name = "shared_l1{{.*}}"} : memref<16xf32, 2>
// CHECK-DAG: aie.buffer(%[[T1]]) {sym_name = "shared_l1{{.*}}"} : memref<32xf32, 2>

module {
  func.func @writer_tiles() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %b0 = memref.alloc() : memref<16xf32, 2>
        %b1 = memref.alloc() : memref<32xf32, 2>
        %f0 = air.token.alloc %b0 : memref<16xf32, 2>
        %e0 = air.token.alloc %b0 init(1) : memref<16xf32, 2>
        %f1 = air.token.alloc %b1 : memref<32xf32, 2>
        %e1 = air.token.alloc %b1 init(1) : memref<32xf32, 2>
        air.herd @first tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%b1, %theirs=%b0, %mf=%f1, %me=%e1, %tf=%f0, %te=%e0) : memref<32xf32, 2>, memref<16xf32, 2>, !air.token, !air.token, !air.token, !air.token attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %zero : f32 to vector<16xf32>
          air.token.acquire %me
          vector.transfer_write %v, %mine[%c0] {in_bounds = [true]} : vector<16xf32>, memref<32xf32, 2>
          air.token.release %mf
          air.token.acquire %tf
          %r = vector.transfer_read %theirs[%c0], %zero {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
          air.token.release %te
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
        air.herd @second tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%b0, %theirs=%b1, %mf=%f0, %me=%e0, %tf=%f1, %te=%e1) : memref<16xf32, 2>, memref<32xf32, 2>, !air.token, !air.token, !air.token, !air.token attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %zero = arith.constant 0.0 : f32
          %v = vector.broadcast %zero : f32 to vector<16xf32>
          air.token.acquire %me
          vector.transfer_write %v, %mine[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          air.token.release %mf
          air.token.acquire %tf
          %r = vector.transfer_read %theirs[%c0], %zero {in_bounds = [true]} : memref<32xf32, 2>, vector<16xf32>
          air.token.release %te
          %own = memref.alloc() : memref<16xf32, 2>
          vector.transfer_write %r, %own[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        }
      }
    }
    return
  }
}
