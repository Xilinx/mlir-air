//===- shim_feed_drain_group_pace.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s | FileCheck %s

// Two MM2S feed channels and one S2MM drain channel, with the drains emitted
// in waves between the feed waves. boundShimFeedBursts paces each drain wave
// as a head group: arm the wave's drains, emit the feeds that precede that
// wave, await the drains, then the next wave. Emitting every feed before any
// drain (or awaiting all drains only at the end) hangs on the NPU for the
// multi-herd FlashAttention shape.

// CHECK-LABEL: aie.runtime_sequence @head_groups
// First head group: drains armed before the feeds they bound.
// CHECK: %[[D0:.*]] = aiex.dma_configure_task_for @out
// CHECK: issue_token = true
// CHECK: aiex.dma_start_task(%[[D0]])
// CHECK-NEXT: %[[D1:.*]] = aiex.dma_configure_task_for @out
// CHECK: issue_token = true
// CHECK: aiex.dma_start_task(%[[D1]])
// CHECK-NOT: aiex.dma_configure_task_for @chanA
// CHECK-NOT: aiex.dma_configure_task_for @chanB
// After both drains start, the first feed wave begins (no earlier chanA/B).
// CHECK: %[[A0:.*]] = aiex.dma_configure_task_for @chanA
// CHECK: aiex.dma_start_task(%[[A0]])
// CHECK-NEXT: %[[B0:.*]] = aiex.dma_configure_task_for @chanB
// CHECK: aiex.dma_start_task(%[[B0]])
// CHECK-NEXT: %[[A1:.*]] = aiex.dma_configure_task_for @chanA
// CHECK: aiex.dma_start_task(%[[A1]])
// CHECK-NEXT: %[[B1:.*]] = aiex.dma_configure_task_for @chanB
// CHECK: aiex.dma_start_task(%[[B1]])
// Group boundary: await the first wave before the next group's feeds.
// CHECK-NEXT: aiex.dma_await_task(%[[D0]])
// CHECK-NEXT: aiex.dma_await_task(%[[D1]])
// CHECK-NOT: aiex.dma_configure_task_for @chanA
// Second head group.
// CHECK: %[[D2:.*]] = aiex.dma_configure_task_for @out
// CHECK: issue_token = true
// CHECK: aiex.dma_start_task(%[[D2]])
// CHECK-NEXT: %[[D3:.*]] = aiex.dma_configure_task_for @out
// CHECK: issue_token = true
// CHECK: aiex.dma_start_task(%[[D3]])
// CHECK-NOT: aiex.dma_configure_task_for @chanA
// CHECK: aiex.dma_configure_task_for @chanA
// CHECK: aiex.dma_start_task
// CHECK-NEXT: aiex.dma_configure_task_for @chanB
// CHECK: aiex.dma_start_task
// CHECK-NEXT: aiex.dma_configure_task_for @chanA
// CHECK: aiex.dma_start_task
// CHECK-NEXT: aiex.dma_configure_task_for @chanB
// CHECK: aiex.dma_start_task
// CHECK-NEXT: aiex.dma_await_task(%[[D2]])
// CHECK-NEXT: aiex.dma_await_task(%[[D3]])

module {
  aie.device(npu2) {
    %t0 = aie.tile(0, 0)
    %t1 = aie.tile(1, 0)
    %t2 = aie.tile(2, 0)
    aie.shim_dma_allocation @out(%t0, S2MM, 0)
    aie.shim_dma_allocation @chanA(%t1, MM2S, 0)
    aie.shim_dma_allocation @chanB(%t2, MM2S, 0)
  } {sym_name = "head_groups_seg"}
  airrt.module_metadata{}
  func.func @head_groups(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %p = airrt.segment_load "head_groups_seg" : i64
    // Wave 1 feeds.
    %a0 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanA} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %b0 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanB} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %a1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanA} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %b1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanB} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    // Drain wave 1.
    %d0 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %d1 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    // Wave 2 feeds.
    %a2 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanA} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %b2 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanB} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %a3 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanA} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %b3 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @chanB} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    // Drain wave 2.
    %d2 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %d3 = airrt.dma_memcpy_nd(%c3_i32, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %a0, %b0, %a1, %b1, %d0, %d1, %a2, %b2, %a3, %b3, %d2, %d3
    return
  }
}
