//===- opt_memtile_dma_bds_share_pointers.mlir -----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" | FileCheck %s

// Folding the affine.apply on a core loop's induction variable into the loop's
// bounds rebuilds the loop; the request that aiecc share pointers in it,
// `aie.share_pointers`, must survive.

// CHECK-LABEL: func.func @f
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c512{{.*}} step %c256
// CHECK: } {aie.share_pointers}
#map = affine_map<()[s0] -> (s0 * 64)>
func.func @f(%arg0: memref<1024xbf16>) {
  %c1 = arith.constant 1 : index
  %l = air.launch async (%x, %y) in (%sx=%c1, %sy=%c1) {
    %s = air.segment @seg async {
      %c1_0 = arith.constant 1 : index
      %h = air.herd @kv async tile (%tx, %ty) in (%hx=%c1_0, %hy=%c1_0) {
        %c0 = arith.constant 0 : index
        %c4 = arith.constant 4 : index
        %c8 = arith.constant 8 : index
        %cst = arith.constant 0.000000e+00 : bf16
        %t0, %a = air.execute -> (memref<1024xbf16, 2 : i32>) {
          %m = memref.alloc() : memref<1024xbf16, 2 : i32>
          air.execute_terminator %m : memref<1024xbf16, 2 : i32>
        }
        %1 = scf.for %i = %c0 to %c8 step %c4 iter_args(%t = %t0) -> (!air.async.token) {
          %j = affine.apply #map()[%i]
          %tok = air.execute [%t] {
            %v = vector.transfer_read %a[%j], %cst {in_bounds = [true]} : memref<1024xbf16, 2 : i32>, vector<64xbf16>
            vector.transfer_write %v, %a[%j] {in_bounds = [true]} : vector<64xbf16>, memref<1024xbf16, 2 : i32>
          }
          scf.yield %tok : !air.async.token
        } {aie.share_pointers}
        air.wait_all [%1]
      }
    }
  }
  return
}
