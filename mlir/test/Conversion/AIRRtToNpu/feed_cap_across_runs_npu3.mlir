//===- feed_cap_across_runs_npu3.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s | FileCheck %s

// Six feeds on one shim channel, split into two runs of three by the await
// of a drain between them. The first run's feeds can still be in flight when
// the second starts, so the channel's cap of four started, unawaited feeds
// must count them: the fifth and sixth starts await the first and second.
// Capped run by run, neither run reaches four and nothing is awaited.

// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK: %[[F0:.*]] = aiex.dma_configure_task_for @feed
// CHECK: %[[F1:.*]] = aiex.dma_configure_task_for @feed
// CHECK: aiex.dma_configure_task_for @feed
// CHECK: aiex.dma_configure_task_for @drain
// CHECK: aiex.dma_await_task
// CHECK: aiex.dma_configure_task_for @feed
// CHECK: aiex.dma_configure_task_for @feed
// CHECK: aiex.dma_await_task(%[[F0]])
// CHECK-NEXT: aiex.dma_start_task
// CHECK: aiex.dma_configure_task_for @feed
// CHECK: aiex.dma_await_task(%[[F1]])
// CHECK-NEXT: aiex.dma_start_task

module {
  aie.device(npu3) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feed(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drain(%tile_0_0, S2MM, 0)
    %mem_0_2 = aie.mem(%tile_0_2) {
      aie.end
    }
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<384xi32>, %arg1: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %c192_i64 = arith.constant 192 : i64
    %c256_i64 = arith.constant 256 : i64
    %c320_i64 = arith.constant 320 : i64
    %f = arith.constant 4 : i32
    %d = arith.constant 5 : i32
    %0 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    %1 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c64_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    %2 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c128_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    %g = airrt.dma_memcpy_nd(%d, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @drain} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %g
    %3 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c192_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    %4 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c256_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    %5 = airrt.dma_memcpy_nd(%f, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c320_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feed} : (i32, i64, i64, memref<384xi32>) : !airrt.event
    airrt.wait_all %0, %1, %2, %3, %4, %5 {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}
