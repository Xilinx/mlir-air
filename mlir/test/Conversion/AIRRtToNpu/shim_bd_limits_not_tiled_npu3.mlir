//===- shim_bd_limits_not_tiled_npu3.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu -verify-diagnostics %s | FileCheck %s

// A shim transfer whose innermost wrap exceeds the BD limits is tiled on npu1
// and npu2 (tile_illegal_wrap_alignment.mlir). On npu3 it is left as one
// transfer, with a remark.

// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.dma_bd(%arg0 : memref<262273xbf16> offset = 0 len = 131136 sizes = [2, 1, 1, 131136] strides = [131137, 0, 0, 1])
module {
  aie.device(npu3) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<262273xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c131136_i64 = arith.constant 131136 : i64
    %c131137_i64 = arith.constant 131137 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    // expected-remark @+1 {{exceeds the shim buffer descriptor limits; it is not tiled on this device}}
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c2_i64, %c1_i64, %c1_i64, %c131136_i64], [%c131137_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<262273xbf16>) : !airrt.event
    return
  }
}
