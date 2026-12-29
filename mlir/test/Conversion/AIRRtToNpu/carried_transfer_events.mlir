//===- carried_transfer_events.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu -split-input-file -verify-diagnostics %s | FileCheck %s

// A runtime loop waits on each trip's drain one trip later: the drain's event
// rides an iter_arg to the next trip, and the last trip's leaves as the
// loop's result. The loop carries the drain's task instead: the first trip is
// peeled under a guard that the loop runs, the next trips await (and free) the
// previous trip's task where they waited on the event, and the last trip's is
// awaited after the loop. The feed, waited on in its own trip, is freed there.

// CHECK-LABEL: aie.runtime_sequence @drain_one_trip_later
// CHECK:       %[[RUNS:.*]] = arith.cmpi
// CHECK:       scf.if %[[RUNS]] {
// CHECK:         %[[F0:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK:         aiex.dma_start_task(%[[F0]])
// CHECK:         %[[D0:.*]] = aiex.dma_configure_task_for @out0
// CHECK:         aiex.dma_start_task(%[[D0]])
// CHECK:         aiex.dma_free_task(%[[F0]])
// CHECK-NOT:     aiex.dma_await_task
// CHECK:         %[[R:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[PREV:.*]] = %[[D0]]) -> (index) {
// CHECK:           %[[F:.*]] = aiex.dma_configure_task_for @feedIn
// CHECK:           %[[D:.*]] = aiex.dma_configure_task_for @out0
// CHECK:           aiex.dma_start_task(%[[D]])
// CHECK:           aiex.dma_free_task(%[[F]])
// CHECK-NEXT:      aiex.dma_await_task(%[[PREV]])
// CHECK-NEXT:      aiex.dma_free_task(%[[PREV]])
// CHECK-NEXT:      scf.yield %[[D]] : index
// CHECK:         aiex.dma_await_task(%[[R]])
// CHECK-NEXT:    aiex.dma_free_task(%[[R]])
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @drain_one_trip_later(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %f
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// A feed carried to the next trip, joined with the drain: the wait on it frees
// the feed's task (a feed is not awaited) and awaits the drain's. The join only
// passes the event on, so nothing is awaited in the trip itself. The loop's
// own offset rides along; a loop that does not run returns its init.

// CHECK-LABEL: aie.runtime_sequence @feed_and_offset
// CHECK:       %[[G:.*]] = scf.if %{{.*}} -> (index) {
// CHECK:         aiex.dma_configure_task_for @out0
// CHECK-NOT:     aiex.dma_await_task
// CHECK-NOT:     aiex.dma_free_task
// CHECK:         %[[R:.*]]:3 = scf.for %{{.*}} iter_args(%[[OFF:.*]] = %{{.*}}, %[[PF:.*]] = %{{.*}}, %[[PD:.*]] = %{{.*}}) -> (index, index, index) {
// CHECK:           aiex.dma_free_task(%[[PF]])
// CHECK-NEXT:      aiex.dma_await_task(%[[PD]])
// CHECK-NEXT:      aiex.dma_free_task(%[[PD]])
// CHECK:         aiex.dma_free_task(%[[R]]#1)
// CHECK-NEXT:    aiex.dma_await_task(%[[R]]#2)
// CHECK-NEXT:    aiex.dma_free_task(%[[R]]#2)
// CHECK-NEXT:    scf.yield %[[R]]#0 : index
// CHECK:       } else {
// CHECK:         scf.yield %{{.*}} : index
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @feed_and_offset(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r:2 = scf.for %w = %c0 to %nn step %c1 iter_args(%o = %c0, %prev = %e0) -> (index, !airrt.event) {
      %off = arith.index_cast %o : index to i64
      %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      %j = airrt.wait_all %f, %d : !airrt.event
      %next = arith.addi %o, %c64 : index
      scf.yield %next, %j : index, !airrt.event
    }
    airrt.wait_all %r#1 {"air.launch_end"}
    return
  }
}

// -----

// A trip that carries a transfer from before the loop: not supported.
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
  } {sym_name = "seg"}
  func.func @from_before(%arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %drain = arith.constant 5 : i32
    %nn = arith.index_cast %n : i32 to index
    %d0 = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
    // expected-error @+1 {{carries a transfer across trips from before the loop, which is not supported}}
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %d0) -> (!airrt.event) {
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c64_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// The previous trip's drain is waited on twice: it is awaited once. The current
// trip's other drain (on another channel; one behind it on the same channel
// would be awaited in channel order), also waited on in its own trip, is
// awaited there and not carried; the wait naming both keeps the current one as
// an ordinary wait.

// CHECK-LABEL: aie.runtime_sequence @mixed_and_repeated
// CHECK:       scf.if
// CHECK:         %[[D0:.*]] = aiex.dma_configure_task_for @out0
// CHECK:         %[[E0:.*]] = aiex.dma_configure_task_for @out1
// CHECK:         aiex.dma_await_task(%[[E0]])
// CHECK:         scf.for %{{.*}} iter_args(%[[PREV:.*]] = %[[D0]]) -> (index)
// CHECK:           %[[D:.*]] = aiex.dma_configure_task_for @out0
// CHECK:           %[[E:.*]] = aiex.dma_configure_task_for @out1
// CHECK:           aiex.dma_await_task(%[[E]])
// CHECK:           aiex.dma_await_task(%[[PREV]])
// CHECK-NOT:       aiex.dma_await_task(%[[PREV]])
// CHECK:           scf.yield %[[D]]
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @out1(%tile_0_0, S2MM, 1)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @mixed_and_repeated(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %e = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c64_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out1} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev, %e
      airrt.wait_all %prev
      %j = airrt.wait_all %d, %e : !airrt.event
      scf.yield %j : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// An unsigned loop is guarded, and rebuilt, with an unsigned compare.

// CHECK-LABEL: aie.runtime_sequence @unsigned_loop
// CHECK:       arith.cmpi u{{gt|lt}}
// CHECK:       scf.for unsigned
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @unsigned_loop(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_castui %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for unsigned %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// The last trip's drain is waited on after a feed it may need: moving the wait
// to right after the loop could block that feed. Not supported.
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @wait_after_work(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
    // expected-error @+1 {{waits on a loop's last trip of carried transfers after other work, which is not supported}}
    airrt.wait_all %r, %f
    return
  }
}

// -----

// The carried event also feeds a join: not supported.
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @other_use(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      // expected-error @+1 {{uses a loop-carried transfer event other than by a blocking wait in the loop body, which is not supported}}
      %j = airrt.wait_all %prev : !airrt.event
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// A carried drain with a drain behind it on the same channel, awaited in the
// trip: the channel retires them in order, so the carried one is awaited in its
// own trip too, and the next trip and the loop's end do not await it again.

// CHECK-LABEL: aie.runtime_sequence @same_channel_behind
// CHECK:       scf.for %{{.*}} iter_args(%[[PREV:.*]] = %{{.*}}) -> (index)
// CHECK-NOT:     aiex.dma_await_task(%[[PREV]])
// CHECK:         scf.yield
// CHECK-NOT:   aiex.dma_await_task
// CHECK:       }
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @out1(%tile_0_0, S2MM, 1)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @same_channel_behind(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %e = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c64_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %e
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// A wait air-defer-host-loop-waits made (air.prev_trip_wait) at the trip's end:
// the previous trip's drain is awaited, and freed, before the trip's first wait
// on its own transfers.

// CHECK-LABEL: aie.runtime_sequence @prev_trip_wait
// CHECK:       scf.for %{{.*}} iter_args(%[[PREV:.*]] = %{{.*}}) -> (index)
// CHECK:         %[[E:.*]] = aiex.dma_configure_task_for @out1
// CHECK:         aiex.dma_start_task(%[[E]])
// CHECK-NEXT:    aiex.dma_await_task(%[[PREV]])
// CHECK-NEXT:    aiex.dma_free_task(%[[PREV]])
// CHECK-NEXT:    aiex.dma_await_task(%[[E]])
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @out1(%tile_0_0, S2MM, 1)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @prev_trip_wait(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %e = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out1} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %e
      airrt.wait_all %prev {air.prev_trip_wait}
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r
    return
  }
}

// -----

// A queue chain (air-defer-host-loop-waits): each trip's drain joins the
// previous trip's on its channel, a join the trip does not block on. The trip
// issues its drain without waiting -- the channel runs its tasks in order --
// and releases the previous trip's at its end (before its first wait, had it
// one); the last trip's is awaited after the loop.

// CHECK-LABEL: aie.runtime_sequence @queue_chain
// CHECK:       scf.for %{{.*}} iter_args(%[[PREV:.*]] = %{{.*}}) -> (index)
// CHECK:         %[[D:.*]] = aiex.dma_configure_task_for @out0
// CHECK:         aiex.dma_start_task(%[[D]])
// CHECK-NOT:     aiex.dma_await_task(%[[D]])
// CHECK:         aiex.dma_await_task(%[[PREV]])
// CHECK-NEXT:    aiex.dma_free_task(%[[PREV]])
// CHECK:         scf.yield %[[D]] : index
// CHECK:       aiex.dma_await_task
module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @queue_chain(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %n: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %drain = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "seg"} : () -> i64
    %nn = arith.index_cast %n : i32 to index
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %w = %c0 to %nn step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %j = airrt.wait_all %d, %prev : !airrt.event
      scf.yield %j : !airrt.event
    }
    %done = airrt.wait_all %r : !airrt.event
    airrt.wait_all %done {"air.launch_end"}
    return
  }
}
