//===- air_shimcpy_to_aie_npu3.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// air_shimcpy_to_npu.mlir on npu3: the herd lowers to an npu3 device with the
// same shim-to-core flow as on npu1, and the shim end gets an
// aie.shim_dma_allocation.

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" --split-input-file | FileCheck %s

// CHECK-LABEL:   aie.device(npu3) @herd1 {
// CHECK-DAG:  %[[VAL_0:.*]] = aie.tile(0, 2)
// CHECK-DAG:  %[[VAL_1:.*]] = aie.logical_tile<ShimNOCTile>(?, ?)
// CHECK-DAG:  %[[VAL_2:.*]] = aie.lock(%[[VAL_0]], 1) {init = 1 : i32}
// CHECK-DAG:  %[[VAL_3:.*]] = aie.lock(%[[VAL_0]], 0) {init = 0 : i32}
// CHECK-DAG:  %[[VAL_4:.*]] = aie.buffer(%[[VAL_0]]) {{{.*}}} : memref<1024xi32, 2>
// CHECK:  aie.mem(%[[VAL_0]]) {
// CHECK:    aie.dma_start(S2MM, 0, ^bb1, ^bb2)
// CHECK:  ^bb1:
// CHECK:    aie.use_lock(%[[VAL_2]], AcquireGreaterEqual, %{{.*}})
// CHECK:    aie.dma_bd(%[[VAL_4]] : memref<1024xi32, 2> offset = 0 len = 1024)
// CHECK:    aie.use_lock(%[[VAL_3]], Release, %{{.*}})
// CHECK:    aie.next_bd ^bb1
// CHECK:  ^bb2:
// CHECK:    aie.end
// CHECK:  }
// CHECK:  aie.core(%[[VAL_0]]) {
// CHECK:    cf.br ^bb1
// CHECK:  ^bb1:
// CHECK:    cf.br ^bb2
// CHECK:  ^bb2:
// CHECK:    aie.use_lock(%[[VAL_3]], AcquireGreaterEqual, %{{.*}})
// CHECK:    aie.use_lock(%[[VAL_2]], Release, %{{.*}})
// CHECK:    aie.end
// CHECK:  aie.flow(%[[VAL_1]], DMA : 0, %[[VAL_0]], DMA : 0)
// CHECK:  aie.shim_dma_allocation @airMemcpyId1(%[[VAL_1]], MM2S, 0)
// CHECK: @func1

func.func @func1(%arg0 : memref<1024xi32>, %arg1 : memref<1024xi32>) -> () {
  %herd_cols = arith.constant 1 : index
  %herd_rows = arith.constant 1 : index
  air.herd tile(%tx, %ty) in (%size_x = %herd_cols, %size_y = %herd_rows) args(%ext0 = %arg0, %ext1 = %arg1) : memref<1024xi32>, memref<1024xi32> attributes { sym_name="herd1"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %buf0 = memref.alloc() : memref<1024xi32, 2>
    air.dma_memcpy_nd (%buf0[] [] [], %ext0[%c0] [%c1024] [%c1]) : (memref<1024xi32, 2>, memref<1024xi32>)
    memref.dealloc %buf0 : memref<1024xi32, 2>
  }
  return
}
