//===- shim_feed_two_herd_split.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s | FileCheck %s

// Two herds on disjoint columns: engine (col 0) then FlashAttention (col 1).
// boundShimFeedBursts must flush the first herd before weaving the second so
// FA feeds are not round-robin'd into the engine burst. Drain awaits of the
// first herd that sit among the second herd's feeds are hoisted to the herd
// boundary.

// CHECK-LABEL: aie.runtime_sequence @two_herds
// Engine herd: feed then drain, completed before FA feeds.
// CHECK: %[[E0:.*]] = aiex.dma_configure_task_for @engIn
// CHECK: aiex.dma_start_task(%[[E0]])
// CHECK: %[[EO:.*]] = aiex.dma_configure_task_for @engOut
// CHECK: issue_token = true
// CHECK: aiex.dma_start_task(%[[EO]])
// CHECK: aiex.dma_await_task(%[[EO]])
// CHECK-NOT: aiex.dma_configure_task_for @faIn
// FA herd starts only after the engine drain await.
// CHECK: %[[F0:.*]] = aiex.dma_configure_task_for @faIn
// CHECK: aiex.dma_start_task(%[[F0]])
// CHECK: %[[FO:.*]] = aiex.dma_configure_task_for @faOut
// CHECK: aiex.dma_start_task(%[[FO]])

module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t1 = aie.tile(1, 0)
    %c00 = aie.tile(0, 2)
    %c10 = aie.tile(1, 2)
    aie.shim_dma_allocation @engIn(%t0, MM2S, 0)
    aie.shim_dma_allocation @engOut(%t0, S2MM, 0)
    aie.shim_dma_allocation @faIn(%t1, MM2S, 0)
    aie.shim_dma_allocation @faOut(%t1, S2MM, 0)
    %ce = aie.core(%c00) {
      aie.end
    } {air.herd_name = "engine"}
    %cf = aie.core(%c10) {
      aie.end
    } {air.herd_name = "flash_attn"}
  } {sym_name = "two_herds_seg"}
  airrt.module_metadata{}
  func.func @two_herds(%arg0: memref<64xi32>, %arg1: memref<64xi32>,
                       %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %p = airrt.segment_load "two_herds_seg" : i64
    // Engine: feed then drain.
    %e0 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @engIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %eo = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @engOut} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    // FA: feed then drain. IR places engOut's wait_all after faIn starts, so
    // without herd-split + hoist the engOut await would fence FA mid-burst.
    %f0 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @faIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %e0, %eo
    %fo = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg3[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @faOut} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %f0, %fo
    return
  }
}
