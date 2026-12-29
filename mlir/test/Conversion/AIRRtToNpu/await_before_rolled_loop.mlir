//===- await_before_rolled_loop.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="unroll-feed-loops=true" %s -split-input-file | FileCheck %s

// Each launch iteration feeds a K loop of 20 blocks, a rolled loop awaiting
// each block's task, then a tail block awaited at the iteration's end. The
// next iteration's loop runs on the same channel while the tail's task is
// still open: a channel's tasks complete in order, so the loop's first await
// would take the tail's completion, and the loop would reuse a descriptor
// whose transfer is still running. The tail is awaited before the loop.

// CHECK-LABEL: aie.runtime_sequence @tail_then_loop
// CHECK: scf.for
// CHECK: aiex.dma_await_task
// CHECK: %[[TAIL:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[TAIL]])
// CHECK: aiex.dma_await_task(%[[TAIL]])
// CHECK-NEXT: scf.for
// CHECK: %[[LAST:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[LAST]])
// CHECK-NOT: aiex.dma_await_task(%[[TAIL]])

module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @tail_then_loop(%arg0: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c20 = arith.constant 20 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1280_i64 = arith.constant 1280 : i64
    %c1344_i64 = arith.constant 1344 : i64
    %feed = arith.constant 4 : i32
    scf.for %w = %c0 to %c2 step %c1 {
      %p = airrt.segment_load "seg" : i64
      %wi = arith.index_cast %w : index to i64
      %base = arith.muli %wi, %c1344_i64 : i64
      scf.for %k = %c0 to %c20 step %c1 {
        %ki = arith.index_cast %k : index to i64
        %ko = arith.muli %ki, %c64_i64 : i64
        %off = arith.addi %base, %ko : i64
        %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
        airrt.wait_all %f
      }
      %toff = arith.addi %base, %c1280_i64 : i64
      %t = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %toff], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
      airrt.wait_all %t {"air.launch_end"}
    }
    return
  }
}

// -----

// The tail released in both arms of a branch before the next loop: it is not
// open there, and no await of it goes before the loop.

// CHECK-LABEL: aie.runtime_sequence @tail_awaited_in_branch
// CHECK: %[[TAIL:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[TAIL]])
// CHECK: scf.if
// CHECK-NOT: aiex.dma_await_task(%[[TAIL]])
// CHECK: scf.for

module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @tail_awaited_in_branch(%arg0: memref<4096xi32>, %c: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c20 = arith.constant 20 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1280_i64 = arith.constant 1280 : i64
    %c1344_i64 = arith.constant 1344 : i64
    %feed = arith.constant 4 : i32
    scf.for %w = %c0 to %c2 step %c1 {
      %p = airrt.segment_load "seg" : i64
      %wi = arith.index_cast %w : index to i64
      %base = arith.muli %wi, %c1344_i64 : i64
      scf.for %k = %c0 to %c20 step %c1 {
        %ki = arith.index_cast %k : index to i64
        %ko = arith.muli %ki, %c64_i64 : i64
        %off = arith.addi %base, %ko : i64
        %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
        airrt.wait_all %f
      }
      %toff = arith.addi %base, %c1280_i64 : i64
      %t = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %toff], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      scf.if %c {
        airrt.wait_all %t
      } else {
        airrt.wait_all %t
      }
      %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
      airrt.wait_all {"air.launch_end"}
    }
    return
  }
}
