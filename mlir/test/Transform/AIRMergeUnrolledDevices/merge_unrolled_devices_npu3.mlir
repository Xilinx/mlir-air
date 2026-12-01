//===- merge_unrolled_devices_npu3.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Merging unrolled npu3 devices: two one-column sub-devices merge to a
// two-column device.

// RUN: air-opt %s -air-merge-unrolled-devices | FileCheck %s

// CHECK-LABEL: module
// CHECK: aie.device(npu3_2col) @seg
// CHECK-NOT: aie.device(npu3_1col) @seg_0_0
// CHECK-NOT: aie.device(npu3_1col) @seg_1_0
// The second sub-device is offset by one column, its own width.
// CHECK-DAG: aie.tile(0, 2)
// CHECK-DAG: aie.tile(1, 2)
// CHECK-DAG: aie.buffer({{.*}}) {sym_name = "buf_0_unroll_0"}
// CHECK-DAG: aie.buffer({{.*}}) {sym_name = "buf_0_unroll_1"}

module {
  aie.device(npu3_1col) @seg_0_0 {
    %tile_0_2 = aie.tile(0, 2)
    %buf = aie.buffer(%tile_0_2) {sym_name = "buf_0"} : memref<32xi32, 2 : i32>
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    }
  } {segment_unroll_x = 0 : i64, segment_unroll_y = 0 : i64}
  aie.device(npu3_1col) @seg_1_0 {
    %tile_0_2 = aie.tile(0, 2)
    %buf = aie.buffer(%tile_0_2) {sym_name = "buf_0"} : memref<32xi32, 2 : i32>
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    }
  } {segment_unroll_x = 1 : i64, segment_unroll_y = 0 : i64}
}
