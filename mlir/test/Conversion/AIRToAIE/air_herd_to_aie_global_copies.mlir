//===- air_herd_to_aie_global_copies.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='test-patterns=to-aie-mlir' | FileCheck %s

// Two equal globals keep their own copies, as the two tables of a lookup must.
// A module global named as a herd operand's placeholder is still the one the
// herd reads.

// CHECK-LABEL: aie.device
// CHECK: aie.core
// CHECK: memref.get_global @[[ARG:__air_herd_arg[_0-9]*]] : memref<64xi32>
// CHECK-DAG: memref.get_global @ab_0 : memref<16xf32>
// CHECK-DAG: memref.get_global @cd_0 : memref<16xf32>
// CHECK-DAG: memref.get_global @__air_herd_arg_0 : memref<16xf32>
// CHECK-DAG: memref.global "public" @[[ARG]] : memref<64xi32>
// CHECK-DAG: memref.global "private" constant @ab_0 : memref<16xf32> = dense<2.500000e-01> {air.copy_of = @ab}
// CHECK-DAG: memref.global "private" constant @cd_0 : memref<16xf32> = dense<2.500000e-01> {air.copy_of = @cd}
// CHECK-DAG: memref.global "private" constant @__air_herd_arg_0 : memref<16xf32> = dense<5.000000e-01> {air.copy_of = @__air_herd_arg}
module {
  memref.global "private" constant @ab : memref<16xf32, 2> = dense<0.25>
  memref.global "private" constant @cd : memref<16xf32, 2> = dense<0.25>
  memref.global "private" constant @__air_herd_arg : memref<16xf32, 2> = dense<0.5>
  func.func @foo(%arg0: memref<64xi32>) {
    air.segment @seg args(%a=%arg0) : memref<64xi32> {
      %c1 = arith.constant 1 : index
      air.herd @h tile (%tx, %ty) in (%hx=%c1, %hy=%c1) args(%b=%a) : memref<64xi32> attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0 = arith.constant 0 : index
        %f0 = arith.constant 0.0 : f32
        %in = memref.alloc() : memref<64xi32, 2>
        air.dma_memcpy_nd (%in[] [] [], %b[] [] []) : (memref<64xi32, 2>, memref<64xi32>)
        %t0 = memref.get_global @ab : memref<16xf32, 2>
        %t1 = memref.get_global @cd : memref<16xf32, 2>
        %t2 = memref.get_global @__air_herd_arg : memref<16xf32, 2>
        %v0 = vector.transfer_read %t0[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
        %v1 = vector.transfer_read %t1[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
        %v2 = vector.transfer_read %t2[%c0], %f0 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
        %s0 = arith.addf %v0, %v1 : vector<16xf32>
        %s1 = arith.addf %s0, %v2 : vector<16xf32>
        %out = memref.alloc() : memref<16xf32, 2>
        vector.transfer_write %s1, %out[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
        memref.dealloc %out : memref<16xf32, 2>
        memref.dealloc %in : memref<64xi32, 2>
      }
    }
    return
  }
}
