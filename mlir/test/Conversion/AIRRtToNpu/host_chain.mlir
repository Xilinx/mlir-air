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
