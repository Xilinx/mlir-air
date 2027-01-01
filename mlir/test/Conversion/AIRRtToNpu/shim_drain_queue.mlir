//===- shim_drain_queue.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" %s | FileCheck %s

// Six jobs on paced feeds, each job's output drained on one S2MM channel
// whose task queue holds four. air-to-std armed four drains ahead of the
// feeds and left the last two after their jobs' feeds, behind an await of the
// drain four before them. The lowering keeps that: the fifth drain is
// configured only after the first is awaited (freeing its descriptor and
// queue slot), and the feeds' closing awaits come after the last drain is
// armed -- awaiting the last feeds first would wait on jobs whose output has
// nowhere to go. A second func drives the same device (a runtime sequence of
// its own): each func is still one dispatch, not a multi-launch whose outputs
// would all be armed ahead of its feeds.

// CHECK-LABEL: aie.runtime_sequence @segQ_sequence
// CHECK: %[[D0:.*]] = aiex.dma_configure_task_for @outQ
// CHECK: %[[D1:.*]] = aiex.dma_configure_task_for @outQ
// CHECK: aiex.dma_configure_task_for @outQ
// CHECK: aiex.dma_configure_task_for @outQ
// CHECK: aiex.dma_configure_task_for @inQ
// CHECK: aiex.dma_await_task(%[[D0]])
// CHECK-NEXT: aiex.dma_configure_task_for @outQ
// CHECK: aiex.dma_configure_task_for @inQ
// CHECK: aiex.dma_await_task(%[[D1]])
// CHECK-NEXT: %[[D5:.*]] = aiex.dma_configure_task_for @outQ
// CHECK: aiex.dma_start_task(%[[D5]])
// CHECK-NEXT: aiex.dma_await_task

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @outQ(%t, S2MM, 0)
    aie.shim_dma_allocation @inQ(%t, MM2S, 0)
  } {sym_name = "segQ"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "segQ"} {
    }
  }
  func.func @drains(%out: memref<6x64xi32>, %in: memref<6x64xi32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ci = arith.constant 1 : i32
    %co = arith.constant 2 : i32
    affine.for %a = 0 to 1 {
      %p = airrt.segment_load "segQ" : i64
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %d0 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %d1 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c1, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %d2 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c2, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %d3 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c3, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i0 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i1 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c1, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i2 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c2, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i3 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c3, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i4 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c4, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      airrt.wait_all %d0
      %d4 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c4, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i5 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c5, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      airrt.wait_all %d1
      %d5 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c5, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %e = airrt.wait_all %d2, %d3, %d4, %d5, %i0, %i1, %i2, %i3, %i4, %i5 {"air.launch_end"} : !airrt.event
    } {affine_opt_label = "tiling"}
    return
  }
  func.func @drains2(%out: memref<6x64xi32>, %in: memref<6x64xi32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ci = arith.constant 1 : i32
    %co = arith.constant 2 : i32
    affine.for %a = 0 to 1 {
      %p = airrt.segment_load "segQ" : i64
      %d0 = airrt.dma_memcpy_nd(%co, %c0, %c0, %out[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @cq, metadata = @outQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %i0 = airrt.dma_memcpy_nd(%ci, %c0, %c0, %in[%c0, %c0, %c0, %c0], [%c1, %c1, %c1, %c64], [%c0, %c0, %c64, %c1]) {air.preserve_shim_dma_order, chan_name = @wq, metadata = @inQ} : (i32, i64, i64, memref<6x64xi32>) : !airrt.event
      %e = airrt.wait_all %d0, %i0 {"air.launch_end"} : !airrt.event
    } {affine_opt_label = "tiling"}
    return
  }
}
