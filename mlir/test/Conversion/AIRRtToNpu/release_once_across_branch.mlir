//===- release_once_across_branch.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" -canonicalize -cse --split-input-file %s | FileCheck %s

// A transfer started before a branch and waited in one arm only. The launch's
// end drains every transfer it does not wait on itself, so it waits on this
// one again after the branch: on the path through that arm, a second free of
// the descriptor, or a second await of a token already consumed. Each path
// releases it once: the arms that did not are given the release, and the one
// after the branch goes.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK: scf.if
// CHECK-NEXT: aiex.dma_free_task(%[[T]])
// CHECK-NEXT: } else {
// CHECK-NEXT: aiex.dma_free_task(%[[T]])
// CHECK-NEXT: }
// CHECK-NOT: aiex.dma_free_task
// CHECK: aie.runtime_sequence @feed_in_one_arm
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drainOut(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @feed_in_one_arm(%arg0: memref<64xi32>, %sel: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %t = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %cond = arith.cmpi eq, %sel, %c0_i32 : i32
    %e = scf.if %cond -> (!airrt.event) {
      %w = airrt.wait_all %t : !airrt.event
      scf.yield %w : !airrt.event
    } else {
      %w = airrt.wait_all : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %e {"air.launch_end"}
    return
  }
}

// -----

// The same for a drain: one await on each path.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @drainOut
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK: scf.if
// CHECK-NEXT: aiex.dma_await_task(%[[T]])
// CHECK-NEXT: } else {
// CHECK-NEXT: aiex.dma_await_task(%[[T]])
// CHECK-NEXT: }
// CHECK-NOT: aiex.dma_await_task
// CHECK: aie.runtime_sequence @drain_in_one_arm
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drainOut(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @drain_in_one_arm(%arg0: memref<64xi32>, %sel: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %t = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @drainOut} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %cond = arith.cmpi eq, %sel, %c0_i32 : i32
    %e = scf.if %cond -> (!airrt.event) {
      %w = airrt.wait_all %t : !airrt.event
      scf.yield %w : !airrt.event
    } else {
      %w = airrt.wait_all : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %e {"air.launch_end"}
    return
  }
}

// -----

// Released before the branch: the release in the arm would be a second one on
// every path, and goes.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK-NEXT: aiex.dma_free_task(%[[T]])
// CHECK-NOT: aiex.dma_free_task
// CHECK: aie.runtime_sequence @released_before_branch
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drainOut(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @released_before_branch(%arg0: memref<64xi32>, %sel: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %t = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %t
    %cond = arith.cmpi eq, %sel, %c0_i32 : i32
    %e = scf.if %cond -> (!airrt.event) {
      %w = airrt.wait_all %t : !airrt.event
      scf.yield %w : !airrt.event
    } else {
      %w = airrt.wait_all : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %e {"air.launch_end"}
    return
  }
}

// -----

// The drain awaited in one arm, and a feed started after the branch: the
// await the other path takes stays after that feed, under a copy of the
// branch, rather than moving into the arm ahead of it -- the drain's producer
// may be waiting for the feed.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK: %[[D:.*]] = aiex.dma_configure_task_for @drainOut
// CHECK: aiex.dma_start_task(%[[D]])
// CHECK: scf.if
// CHECK-NEXT: aiex.dma_await_task(%[[D]])
// CHECK-NEXT: }
// CHECK-NOT: aiex.dma_await_task(%[[D]])
// CHECK: %[[F:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: aiex.dma_start_task(%[[F]])
// CHECK: scf.if
// CHECK: aiex.dma_await_task(%[[D]])
// CHECK: }
// CHECK-NOT: aiex.dma_await_task(%[[D]])
// CHECK: aie.runtime_sequence @drain_then_feed
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drainOut(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @drain_then_feed(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %sel: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %t = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @drainOut} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %cond = arith.cmpi eq, %sel, %c0_i32 : i32
    %e = scf.if %cond -> (!airrt.event) {
      %w = airrt.wait_all %t : !airrt.event
      scf.yield %w : !airrt.event
    } else {
      %w = airrt.wait_all : !airrt.event
      scf.yield %w : !airrt.event
    }
    %fid = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%fid, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %e {"air.launch_end"}
    return
  }
}

// -----

// Released in an if within the arm, so not on every path through the arm:
// left as it was, the release after the branch kept.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK: scf.if
// CHECK-NEXT: aiex.dma_free_task(%[[T]])
// CHECK-NEXT: }
// CHECK-NEXT: aiex.dma_free_task(%[[T]])
// CHECK: aie.runtime_sequence @released_in_nested_if
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @drainOut(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @released_in_nested_if(%arg0: memref<64xi32>, %sel: i32, %inner: i1) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %t = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %cond = arith.cmpi eq, %sel, %c0_i32 : i32
    %e = scf.if %cond -> (!airrt.event) {
      %v = scf.if %inner -> (!airrt.event) {
        %w = airrt.wait_all %t : !airrt.event
        scf.yield %w : !airrt.event
      } else {
        %w = airrt.wait_all : !airrt.event
        scf.yield %w : !airrt.event
      }
      scf.yield %v : !airrt.event
    } else {
      %w = airrt.wait_all : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %e {"air.launch_end"}
    return
  }
}
