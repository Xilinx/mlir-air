//===- shim_feeds_before_drains.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s -split-input-file | FileCheck %s

// Two drains lead three feeds, every channel within its queue and no wait
// among them: the control program issues the whole burst without blocking, so
// the drains are running before the first wait either way. The feeds go first,
// each channel in its own order, and the drains follow, in theirs, ahead of
// the drains' awaits.

module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    aie.shim_dma_allocation @D(%t0, S2MM, 0)
    %t1 = aie.tile(1, 0)
    aie.shim_dma_allocation @A(%t1, MM2S, 0)
    %t2 = aie.tile(2, 0)
    aie.shim_dma_allocation @B(%t2, MM2S, 0)
  } {sym_name = "seg"}
  airrt.module_metadata{}
  // CHECK-LABEL: aie.runtime_sequence @feeds_first
  // CHECK: %[[A0:.*]] = aiex.dma_configure_task_for @A
  // CHECK: aiex.dma_start_task(%[[A0]])
  // CHECK: aiex.dma_configure_task_for @B
  // CHECK: aiex.dma_configure_task_for @A
  // CHECK: %[[D0:.*]] = aiex.dma_configure_task_for @D
  // CHECK: aiex.dma_start_task(%[[D0]])
  // CHECK: %[[D1:.*]] = aiex.dma_configure_task_for @D
  // CHECK: aiex.dma_start_task(%[[D1]])
  // CHECK: aiex.dma_await_task(%[[D0]])
  // CHECK: aiex.dma_await_task(%[[D1]])
  func.func @feeds_first(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c2i = arith.constant 2 : i32
    %c3i = arith.constant 3 : i32
    %c4i = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %D0 = airrt.dma_memcpy_nd(%c3i, %c0, %c0, %arg1[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @D} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %D1 = airrt.dma_memcpy_nd(%c3i, %c0, %c0, %arg1[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @D} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A0 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %B0 = airrt.dma_memcpy_nd(%c4i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @B} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A1 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %D0, %D1, %A0, %B0, %A1
    return
  }
}

// -----

// Three feeds on @A are still open when the next burst starts (a feed whose
// place is fixed ends the first burst without a wait). The next burst's two
// feeds on @A would make five: the control program waits on the oldest before
// the fifth starts, so the burst's drains stay ahead of its feeds.

module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    aie.shim_dma_allocation @D(%t0, S2MM, 0)
    %t1 = aie.tile(1, 0)
    aie.shim_dma_allocation @A(%t1, MM2S, 0)
    %t2 = aie.tile(2, 0)
    aie.shim_dma_allocation @B(%t2, MM2S, 0)
  } {sym_name = "seg"}
  airrt.module_metadata{}
  // CHECK-LABEL: aie.runtime_sequence @open_feeds
  // CHECK: aiex.dma_configure_task_for @B
  // CHECK: aiex.dma_configure_task_for @D
  // CHECK: aiex.dma_configure_task_for @D
  // CHECK: aiex.dma_configure_task_for @A
  func.func @open_feeds(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c2i = arith.constant 2 : i32
    %c3i = arith.constant 3 : i32
    %c4i = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %A0 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A1 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A2 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %P0 = airrt.dma_memcpy_nd(%c4i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @B, air.preserve_shim_dma_order} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %D0 = airrt.dma_memcpy_nd(%c3i, %c0, %c0, %arg1[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @D} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %D1 = airrt.dma_memcpy_nd(%c3i, %c0, %c0, %arg1[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @D} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A3 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %A4 = airrt.dma_memcpy_nd(%c2i, %c0, %c0, %arg0[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c0, %c1]) {metadata = @A} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %A0, %A1, %A2, %P0, %D0, %D1, %A3, %A4
    return
  }
}
