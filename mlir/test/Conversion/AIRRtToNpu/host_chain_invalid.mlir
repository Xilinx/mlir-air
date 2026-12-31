//===- host_chain_invalid.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -airrt-to-npu -verify-diagnostics

// Transfer 5 is an alias of transfer 3 (one BD), but their issues set
// different run-time offsets: one BD cannot start at both.

module {
  aie.device(npu2) @seg {
    %mem_tile_0_1 = aie.tile(0, 1)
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
      } {air.host_chain, air.host_chain_aliases = array<i64: 5, 3>, issue_token = true, repeat_count = 3 : i32}
    }
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "seg"} {
    }
  }
  func.func @aliased_offsets(%arg0: i32, %arg1: i32, %arg2: i32) {
    affine.for %arg3 = 0 to 1 {
      %p = airrt.segment_load "seg" : i64
      %0 = arith.index_cast %arg0 : i32 to index
      %1 = arith.index_cast %arg1 : i32 to index
      %2 = arith.index_cast %arg2 : i32 to index
      affine.for %arg4 = 0 to 1 {
        %6 = airrt.wait_all : !airrt.event
        air.channel.issue @KvIn[] offset(%1 : index) length(%0) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        // expected-error @+1 {{shares a BD of its host chain with a transfer of another run-time offset}}
        air.channel.issue @KvIn[] offset(%2 : index) length(%0) {air.host_chain, air.length_bound = 8 : i64, issue_id = 5 : i64}
        airrt.wait_all %6 {air.segment_end}
      }
    }
    return
  }
}
