//===- host_chain.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -airrt-to-npu -split-input-file | FileCheck %s

// A host chain: where the issues of its transfers stand, the sequence writes
// the chain's template, each BD's length the issue's length times the
// elements of one outer unit (256), starts it, and awaits it at its end.

// CHECK-LABEL: aie.runtime_sequence @host_chain
// CHECK: %[[LEN:.*]] = arith.muli %{{.*}}, %c256_i32 : i32
// CHECK: %[[T:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK: aie.dma_bd(%{{.*}} : memref<8x256xi32, 1 : i32> offset = 0 len = %[[LEN]])
// CHECK: } {issue_token = true, repeat_count = 1 : i32}
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK: aiex.dma_await_task(%[[T]])
// CHECK-NOT: air.host_chain
// CHECK-NOT: air.channel.issue
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf2"} : memref<8x256xi32, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @host_chain(%arg0: i32) {
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %1 = arith.index_cast %arg0 : i32 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A host chain task of a run-time repeat count: the runs of its first BD's
// transfers -- 2 in static loops, and those of transfer 3, counted at run
// time -- less one: count + 1.

// CHECK-LABEL: aie.runtime_sequence @host_chain_runs
// CHECK: %[[COUNT:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[RUNS:.*]] = arith.addi %[[COUNT]], %c1 : index
// CHECK: %[[REP:.*]] = arith.index_cast %[[RUNS]] : index to i32
// CHECK: %[[T:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0) repeat %[[REP]] : i32 {
// CHECK: } {issue_token = true}
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK: aiex.dma_await_task(%[[T]])
// CHECK-NOT: air.host_chain
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %lock_0_1 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf2 = aie.buffer(%mem_tile_0_1) {sym_name = "buf2"} : memref<8x256xi32, 1 : i32>
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1_i32 = arith.constant 1 : i32
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf2 : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_runs_div = 1 : i32, air.host_chain_runs_from = array<i64: 3>, air.host_chain_runs_static = 2 : i32, issue_token = true, repeat_count = 0 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @host_chain_runs(%arg0: i32, %arg1: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %1 = arith.index_cast %arg0 : i32 to index
      %2 = arith.index_cast %arg1 : i32 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] length(%1) count(%2) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}

// -----

// A host chain cut into segments (air.host_chain_segment, see air-to-aie): the
// first segment starts with the other chains at the head of the sequence; the
// others, each once the one before it is done, right before the sequence's
// first wait for a DDR transfer (the one transfer of each channel serves every
// run); the last is awaited at the end.

// CHECK-LABEL: aie.runtime_sequence @segments
// CHECK: %[[S0:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S0]])
// CHECK: %[[M:.*]] = aiex.dma_configure_task(%{{.*}}, MM2S, 0)
// CHECK: aiex.dma_start_task(%[[M]])
// CHECK: aiex.dma_configure_task_for @air_L3L2
// CHECK: %[[OUT:.*]] = aiex.dma_configure_task_for @air_Out
// CHECK: aiex.dma_start_task(%[[OUT]])
// CHECK-NEXT: aiex.dma_await_task(%[[S0]])
// CHECK-NEXT: %[[S1:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S1]])
// CHECK-NEXT: aiex.dma_await_task(%[[S1]])
// CHECK-NEXT: %[[S2:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S2]])
// CHECK-NEXT: aiex.dma_await_task(%[[OUT]])
// CHECK: aiex.dma_await_task(%[[S2]])
#loop_annotation = #llvm.loop_annotation<mustProgress = true>
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %lock_0_2 = aie.lock(%tile_0_2, 3) {init = 2 : i32}
    %lock_0_2_0 = aie.lock(%tile_0_2, 2) {init = 0 : i32}
    %lock_0_2_1 = aie.lock(%tile_0_2, 1) {init = 2 : i32}
    %lock_0_2_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32}
    %buf3 = aie.buffer(%tile_0_2) {sym_name = "buf3"} : memref<1024xi8, 2 : i32>
    %buf2 = aie.buffer(%tile_0_2) {sym_name = "buf2"} : memref<1024xi8, 2 : i32>
    %buf1 = aie.buffer(%tile_0_2) {sym_name = "buf1"} : memref<1024xi8, 2 : i32>
    %buf0 = aie.buffer(%tile_0_2) {sym_name = "buf0"} : memref<1024xi8, 2 : i32>
    %__air_external_buffer = aie.external_buffer {sym_name = "__air_external_buffer"} : memref<106496xi8>
    %__air_external_buffer_1 = aie.external_buffer {sym_name = "__air_external_buffer_1"} : memref<122880xi8>
    %mem_0_2 = aie.mem(%tile_0_2) {
      %c1_i32 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb4)
    ^bb1:  // 2 preds: ^bb0, ^bb2
      aie.use_lock(%lock_0_2_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf0 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_1, Release, %c1_i32)
      aie.next_bd ^bb2
    ^bb2:  // pred: ^bb1
      aie.use_lock(%lock_0_2_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf3 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_1, Release, %c1_i32)
      aie.next_bd ^bb1
    ^bb3:  // pred: ^bb4
      aie.end
    ^bb4:  // pred: ^bb0
      %1 = aie.dma_start(S2MM, 0, ^bb5, ^bb3)
    ^bb5:  // 2 preds: ^bb4, ^bb6
      aie.use_lock(%lock_0_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf1 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_0, Release, %c1_i32)
      aie.next_bd ^bb6
    ^bb6:  // pred: ^bb5
      aie.use_lock(%lock_0_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf2 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_0, Release, %c1_i32)
      aie.next_bd ^bb5
    }
    %core_0_2 = aie.core(%tile_0_2) {
      %c1_i32 = arith.constant 1 : i32
      %c120 = arith.constant 120 : index
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      cf.br ^bb1
    ^bb1:  // 2 preds: ^bb0, ^bb1
      scf.for %arg0 = %c0 to %c120 step %c2 {
        aie.use_lock(%lock_0_2_1, AcquireGreaterEqual, %c1_i32)
        aie.use_lock(%lock_0_2_1, AcquireGreaterEqual, %c1_i32)
        aie.use_lock(%lock_0_2_0, AcquireGreaterEqual, %c1_i32)
        %memspacecast = memref.memory_space_cast %buf1 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        %memspacecast_6 = memref.memory_space_cast %buf0 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        func.call @__air_core_compute_shared_0(%memspacecast, %memspacecast_6) : (memref<1024xi8>, memref<1024xi8>) -> ()
        aie.use_lock(%lock_0_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_0, AcquireGreaterEqual, %c1_i32)
        %memspacecast_7 = memref.memory_space_cast %buf2 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        %memspacecast_8 = memref.memory_space_cast %buf3 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        func.call @__air_core_compute_shared_0(%memspacecast_7, %memspacecast_8) : (memref<1024xi8>, memref<1024xi8>) -> ()
        aie.use_lock(%lock_0_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_2, Release, %c1_i32)
      } {loop_annotation = #loop_annotation}
      cf.br ^bb1
    } {air.herd_local_id = array<i64: 0, 0>, air.herd_name = "h", air.herd_size = array<i64: 1, 1>, air.loops, stack_size = 2048 : i32}
    %lock_0_1 = aie.lock(%mem_tile_0_1, 3) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 2) {init = 0 : i32}
    %lock_0_1_4 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_5 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf5 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf5"} : memref<4x1024xi8, 1 : i32>
    %buf4 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf4"} : memref<4x1024xi8, 1 : i32>
    aie.flow(%shim_noc_tile_0_0, DMA : 0, %mem_tile_0_1, DMA : 0)
    aie.flow(%tile_0_2, DMA : 0, %shim_noc_tile_0_0, DMA : 0)
    aie.flow(%mem_tile_0_1, DMA : 0, %tile_0_2, DMA : 0)
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.shim_dma_allocation @air_Out(%shim_noc_tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @air_L3L2(%shim_noc_tile_0_0, MM2S, 0)
    aie.runtime_sequence @__air_issue_templates() {
      %c3_i32 = arith.constant 3 : i32
      %c1_i32 = arith.constant 1 : i32
      %0 = aiex.dma_configure_task(%mem_tile_0_1, MM2S, 0) {
        aie.use_lock(%lock_0_1_5, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 5 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_4, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1_3, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 6 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_aliases = array<i64: 5, 5, 6, 6, 5, 5, 6, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6>, issue_token = true, repeat_count = 14 : i32}
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c3_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 4 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c3_i32)
        aie.next_bd ^bb2
      ^bb2:  // pred: ^bb1
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c3_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb3
      ^bb3:  // pred: ^bb2
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c3_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb4
      ^bb4:  // pred: ^bb3
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb5
      ^bb5:  // pred: ^bb4
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb6
      ^bb6:  // pred: ^bb5
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb7
      ^bb7:  // pred: ^bb6
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb8
      ^bb8:  // pred: ^bb7
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb9
      ^bb9:  // pred: ^bb8
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb10
      ^bb10:  // pred: ^bb9
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb11
      ^bb11:  // pred: ^bb10
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 0, 3, 1, 1>, issue_token = true}
      %2 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb2
      ^bb2:  // pred: ^bb1
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb3
      ^bb3:  // pred: ^bb2
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb4
      ^bb4:  // pred: ^bb3
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb5
      ^bb5:  // pred: ^bb4
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb6
      ^bb6:  // pred: ^bb5
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb7
      ^bb7:  // pred: ^bb6
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb8
      ^bb8:  // pred: ^bb7
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb9
      ^bb9:  // pred: ^bb8
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb10
      ^bb10:  // pred: ^bb9
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb11
      ^bb11:  // pred: ^bb10
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 1, 3, 1, 1>, issue_token = true}
      %3 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 2, 3, 1, 1>, issue_token = true}
    }
    func.func private @__air_core_compute_shared_0(%arg0: memref<1024xi8> {llvm.noalias}, %arg1: memref<1024xi8> {llvm.noalias}) attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline} {
      %c0 = arith.constant 0 : index
      %c1024 = arith.constant 1024 : index
      %c32 = arith.constant 32 : index
      %c0_i8 = arith.constant 0 : i8
      scf.for %arg2 = %c0 to %c1024 step %c32 {
        %0 = vector.transfer_read %arg0[%arg2], %c0_i8 {in_bounds = [true]} : memref<1024xi8>, vector<32xi8>
        vector.transfer_write %0, %arg1[%arg2] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8>
      } {loop_annotation = #loop_annotation}
      return
    }
  } {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [{channel = 2 : i64, col = 0 : i64, id = 3 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 4 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 11 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 13 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 15 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 17 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 19 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 21 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 23 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 25 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 27 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 29 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 31 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 33 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 35 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 37 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 39 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 41 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 43 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 45 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 47 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 49 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 51 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 53 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 55 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 57 : i64, location = 0 : i64, row = -3 : i64}], sym_name = "seg"} {
      airrt.herd_metadata {dma_allocations = [{channel = 0 : i64, col = 0 : i64, id = 60 : i64, location = 0 : i64, row = 0 : i64}, {channel = 0 : i64, col = 0 : i64, id = 62 : i64, location = 0 : i64, row = 0 : i64}], loc_x = 0 : i64, loc_y = 2 : i64, size_x = 1 : i64, size_y = 1 : i64, sym_name = "h"}
    }
  }
  func.func @segments(%arg0: memref<106496xi8>, %arg1: memref<122880xi8>, %arg2: i32) {
    %c60_i32 = arith.constant 60 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0_i64 = arith.constant 0 : i64
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg3 : index to i64
      %1 = airrt.dma_memcpy_nd(%c60_i32, %0, %c0_i64, %arg1[0, 0, 0, 0], [1, 1, 1, 122880], [0, 0, 0, 1]) {chan_name = @Out, metadata = @air_Out} : (i32, i64, i64, memref<122880xi8>) : !airrt.event
      %2 = airrt.dma_memcpy_nd(%c3_i32, %0, %c0_i64, %arg0[0, 0, 0, 0], [1, 1, 1, 106496], [0, 0, 0, 1]) {chan_name = @L3L2, metadata = @air_L3L2} : (i32, i64, i64, memref<106496xi8>) : !airrt.event
      affine.for %arg4 = 0 to 1 {
        %3 = arith.index_cast %arg2 : i32 to index
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 3 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 4 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 5 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 6 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 7 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 8 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 9 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 10 : i64}
        %h = airrt.herd_load "h" () {segment_name = "seg"} : () -> i64
      }
      airrt.wait_all %1, %2 {air.launch_end}
    } {affine_opt_label = "tiling"}
    return
  }
}

// -----

// A wait between a dispatch's DDR transfers (the host reads the first half of
// the output before it sends the rest of the input). The chain (26 fills, in
// segments of 12, 12 and 2) is fed by @air_L3L2, whose flow ends at its
// memtile channel: 12 fills by the first transfer, 14 by the second. The
// first wait comes when only the first segment's fills are fed, so the later
// segments go before the first wait after the second transfer, not before the
// first wait.

// CHECK-LABEL: aie.runtime_sequence @segments_fills
// CHECK: %[[S0:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S0]])
// CHECK: %[[OUT1:.*]] = aiex.dma_configure_task_for @air_Out
// CHECK: aiex.dma_await_task(%[[OUT1]])
// CHECK-NOT: aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: %[[OUT2:.*]] = aiex.dma_configure_task_for @air_Out
// CHECK: aiex.dma_start_task(%[[OUT2]])
// CHECK: aiex.dma_await_task(%[[S0]])
// CHECK-NEXT: %[[S1:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S1]])
// CHECK-NEXT: aiex.dma_await_task(%[[S1]])
// CHECK-NEXT: %[[S2:.*]] = aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aiex.dma_start_task(%[[S2]])
// CHECK: aiex.dma_await_task(%[[OUT2]])
#loop_annotation = #llvm.loop_annotation<mustProgress = true>
module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %lock_0_2 = aie.lock(%tile_0_2, 3) {init = 2 : i32}
    %lock_0_2_0 = aie.lock(%tile_0_2, 2) {init = 0 : i32}
    %lock_0_2_1 = aie.lock(%tile_0_2, 1) {init = 2 : i32}
    %lock_0_2_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32}
    %buf3 = aie.buffer(%tile_0_2) {sym_name = "buf3"} : memref<1024xi8, 2 : i32>
    %buf2 = aie.buffer(%tile_0_2) {sym_name = "buf2"} : memref<1024xi8, 2 : i32>
    %buf1 = aie.buffer(%tile_0_2) {sym_name = "buf1"} : memref<1024xi8, 2 : i32>
    %buf0 = aie.buffer(%tile_0_2) {sym_name = "buf0"} : memref<1024xi8, 2 : i32>
    %__air_external_buffer = aie.external_buffer {sym_name = "__air_external_buffer"} : memref<106496xi8>
    %__air_external_buffer_1 = aie.external_buffer {sym_name = "__air_external_buffer_1"} : memref<122880xi8>
    %mem_0_2 = aie.mem(%tile_0_2) {
      %c1_i32 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb4)
    ^bb1:  // 2 preds: ^bb0, ^bb2
      aie.use_lock(%lock_0_2_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf0 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_1, Release, %c1_i32)
      aie.next_bd ^bb2
    ^bb2:  // pred: ^bb1
      aie.use_lock(%lock_0_2_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf3 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_1, Release, %c1_i32)
      aie.next_bd ^bb1
    ^bb3:  // pred: ^bb4
      aie.end
    ^bb4:  // pred: ^bb0
      %1 = aie.dma_start(S2MM, 0, ^bb5, ^bb3)
    ^bb5:  // 2 preds: ^bb4, ^bb6
      aie.use_lock(%lock_0_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf1 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_0, Release, %c1_i32)
      aie.next_bd ^bb6
    ^bb6:  // pred: ^bb5
      aie.use_lock(%lock_0_2, AcquireGreaterEqual, %c1_i32)
      aie.dma_bd(%buf2 : memref<1024xi8, 2 : i32> offset = 0 len = 1024) {task_id = 0 : i32}
      aie.use_lock(%lock_0_2_0, Release, %c1_i32)
      aie.next_bd ^bb5
    }
    %core_0_2 = aie.core(%tile_0_2) {
      %c1_i32 = arith.constant 1 : i32
      %c120 = arith.constant 120 : index
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      cf.br ^bb1
    ^bb1:  // 2 preds: ^bb0, ^bb1
      scf.for %arg0 = %c0 to %c120 step %c2 {
        aie.use_lock(%lock_0_2_1, AcquireGreaterEqual, %c1_i32)
        aie.use_lock(%lock_0_2_1, AcquireGreaterEqual, %c1_i32)
        aie.use_lock(%lock_0_2_0, AcquireGreaterEqual, %c1_i32)
        %memspacecast = memref.memory_space_cast %buf1 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        %memspacecast_6 = memref.memory_space_cast %buf0 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        func.call @__air_core_compute_shared_0(%memspacecast, %memspacecast_6) : (memref<1024xi8>, memref<1024xi8>) -> ()
        aie.use_lock(%lock_0_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_0, AcquireGreaterEqual, %c1_i32)
        %memspacecast_7 = memref.memory_space_cast %buf2 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        %memspacecast_8 = memref.memory_space_cast %buf3 : memref<1024xi8, 2 : i32> to memref<1024xi8>
        func.call @__air_core_compute_shared_0(%memspacecast_7, %memspacecast_8) : (memref<1024xi8>, memref<1024xi8>) -> ()
        aie.use_lock(%lock_0_2, Release, %c1_i32)
        aie.use_lock(%lock_0_2_2, Release, %c1_i32)
      } {loop_annotation = #loop_annotation}
      cf.br ^bb1
    } {air.herd_local_id = array<i64: 0, 0>, air.herd_name = "h", air.herd_size = array<i64: 1, 1>, air.loops, stack_size = 2048 : i32}
    %lock_0_1 = aie.lock(%mem_tile_0_1, 3) {init = 1 : i32}
    %lock_0_1_3 = aie.lock(%mem_tile_0_1, 2) {init = 0 : i32}
    %lock_0_1_4 = aie.lock(%mem_tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_5 = aie.lock(%mem_tile_0_1, 0) {init = 0 : i32}
    %buf5 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf5"} : memref<4x1024xi8, 1 : i32>
    %buf4 = aie.buffer(%mem_tile_0_1) {air.counted_lock, sym_name = "buf4"} : memref<4x1024xi8, 1 : i32>
    aie.flow(%shim_noc_tile_0_0, DMA : 0, %mem_tile_0_1, DMA : 0)
    aie.flow(%tile_0_2, DMA : 0, %shim_noc_tile_0_0, DMA : 0)
    aie.flow(%mem_tile_0_1, DMA : 0, %tile_0_2, DMA : 0)
    %memtile_dma_0_1 = aie.memtile_dma(%mem_tile_0_1) {
      aie.end
    }
    aie.shim_dma_allocation @air_Out(%shim_noc_tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @air_L3L2(%shim_noc_tile_0_0, MM2S, 0)
    aie.runtime_sequence @__air_issue_templates() {
      %c3_i32 = arith.constant 3 : i32
      %c1_i32 = arith.constant 1 : i32
      %0 = aiex.dma_configure_task(%mem_tile_0_1, MM2S, 0) {
        aie.use_lock(%lock_0_1_5, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 5 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_4, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1_3, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 6 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_aliases = array<i64: 5, 5, 6, 6, 5, 5, 6, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6, 8, 5, 10, 6>, issue_token = true, repeat_count = 14 : i32}
      %1 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 3 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c3_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 4 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c3_i32)
        aie.next_bd ^bb2
      ^bb2:  // pred: ^bb1
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c3_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb3
      ^bb3:  // pred: ^bb2
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c3_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb4
      ^bb4:  // pred: ^bb3
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb5
      ^bb5:  // pred: ^bb4
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb6
      ^bb6:  // pred: ^bb5
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb7
      ^bb7:  // pred: ^bb6
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb8
      ^bb8:  // pred: ^bb7
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb9
      ^bb9:  // pred: ^bb8
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb10
      ^bb10:  // pred: ^bb9
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb11
      ^bb11:  // pred: ^bb10
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 0, 3, 1, 1>, issue_token = true}
      %2 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb2
      ^bb2:  // pred: ^bb1
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb3
      ^bb3:  // pred: ^bb2
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb4
      ^bb4:  // pred: ^bb3
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb5
      ^bb5:  // pred: ^bb4
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb6
      ^bb6:  // pred: ^bb5
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb7
      ^bb7:  // pred: ^bb6
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb8
      ^bb8:  // pred: ^bb7
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb9
      ^bb9:  // pred: ^bb8
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.next_bd ^bb10
      ^bb10:  // pred: ^bb9
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb11
      ^bb11:  // pred: ^bb10
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 1, 3, 1, 1>, issue_token = true}
      %3 = aiex.dma_configure_task(%mem_tile_0_1, S2MM, 0) {
        aie.use_lock(%lock_0_1_4, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf5 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 7 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_5, Release, %c1_i32)
        aie.next_bd ^bb1
      ^bb1:  // pred: ^bb0
        aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_i32)
        aie.dma_bd(%buf4 : memref<4x1024xi8, 1 : i32> offset = 0 len = 4096) {air.host_chain = 9 : i64, task_id = 0 : i32}
        aie.use_lock(%lock_0_1_3, Release, %c1_i32)
        aie.end
      } {air.host_chain, air.host_chain_segment = array<i64: 2, 3, 1, 1>, issue_token = true}
    }
    func.func private @__air_core_compute_shared_0(%arg0: memref<1024xi8> {llvm.noalias}, %arg1: memref<1024xi8> {llvm.noalias}) attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline} {
      %c0 = arith.constant 0 : index
      %c1024 = arith.constant 1024 : index
      %c32 = arith.constant 32 : index
      %c0_i8 = arith.constant 0 : i8
      scf.for %arg2 = %c0 to %c1024 step %c32 {
        %0 = vector.transfer_read %arg0[%arg2], %c0_i8 {in_bounds = [true]} : memref<1024xi8>, vector<32xi8>
        vector.transfer_write %0, %arg1[%arg2] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8>
      } {loop_annotation = #loop_annotation}
      return
    }
  } {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [{channel = 2 : i64, col = 0 : i64, id = 3 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 4 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 11 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 13 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 15 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 17 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 19 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 21 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 23 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 25 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 27 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 29 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 31 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 33 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 35 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 37 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 39 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 41 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 43 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 45 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 47 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 49 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 51 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 53 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 55 : i64, location = 0 : i64, row = -3 : i64}, {channel = 2 : i64, col = 0 : i64, id = 57 : i64, location = 0 : i64, row = -3 : i64}], sym_name = "seg"} {
      airrt.herd_metadata {dma_allocations = [{channel = 0 : i64, col = 0 : i64, id = 60 : i64, location = 0 : i64, row = 0 : i64}, {channel = 0 : i64, col = 0 : i64, id = 62 : i64, location = 0 : i64, row = 0 : i64}], loc_x = 0 : i64, loc_y = 2 : i64, size_x = 1 : i64, size_y = 1 : i64, sym_name = "h"}
    }
  }
  func.func @segments_fills(%arg0: memref<106496xi8>, %arg1: memref<122880xi8>, %arg2: i32) {
    %c60_i32 = arith.constant 60 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0_i64 = arith.constant 0 : i64
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg3 : index to i64
      %1 = airrt.dma_memcpy_nd(%c60_i32, %0, %c0_i64, %arg1[0, 0, 0, 0], [1, 1, 1, 61440], [0, 0, 0, 1]) {chan_name = @Out, metadata = @air_Out} : (i32, i64, i64, memref<122880xi8>) : !airrt.event
      %2 = airrt.dma_memcpy_nd(%c3_i32, %0, %c0_i64, %arg0[0, 0, 0, 0], [1, 1, 1, 49152], [0, 0, 0, 1]) {chan_name = @L3L2, metadata = @air_L3L2} : (i32, i64, i64, memref<106496xi8>) : !airrt.event
      airrt.wait_all %1
      %5 = airrt.dma_memcpy_nd(%c60_i32, %0, %c0_i64, %arg1[0, 0, 0, 61440], [1, 1, 1, 61440], [0, 0, 0, 1]) {chan_name = @Out, metadata = @air_Out} : (i32, i64, i64, memref<122880xi8>) : !airrt.event
      %6 = airrt.dma_memcpy_nd(%c3_i32, %0, %c0_i64, %arg0[0, 0, 0, 49152], [1, 1, 1, 57344], [0, 0, 0, 1]) {chan_name = @L3L2, metadata = @air_L3L2} : (i32, i64, i64, memref<106496xi8>) : !airrt.event
      affine.for %arg4 = 0 to 1 {
        %3 = arith.index_cast %arg2 : i32 to index
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 3 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 4 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 5 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 6 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 7 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 8 : i64}
        air.channel.issue  @L3L2[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 9 : i64}
        air.channel.issue  @L2L1[] length(%3) {air.host_chain, air.length_bound = 4 : i64, issue_id = 10 : i64}
        %h = airrt.herd_load "h" () {segment_name = "seg"} : () -> i64
      }
      airrt.wait_all %2, %5, %6 {air.launch_end}
    } {affine_opt_label = "tiling"}
    return
  }
}
