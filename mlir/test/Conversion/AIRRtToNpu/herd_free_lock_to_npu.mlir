//===- herd_free_lock_to_npu.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu -split-input-file %s | FileCheck %s

// A core with a free lock reruns its herd. Before each arm the sequence waits
// until the core has read the previous one (its free lock, lock 1 of tile
// (0, 2), is back at 1), takes the lock, and only then writes the RTP word and
// sets the herd lock. Without the wait, the next iteration's write could land
// before the core has read this one.

// CHECK-LABEL: aie.runtime_sequence @in_loop
// CHECK-DAG: %[[ADDR:.*]] = arith.constant 126992 : i32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK-DAG: %[[MASK:.*]] = arith.constant 63 : i32
// CHECK: scf.for
// CHECK-NEXT: aiex.npu.maskpoll(%[[ADDR]], %[[ONE]], %[[MASK]]) {column = 0 : i32, row = 2 : i32}
// CHECK-NEXT: aiex.set_lock(%__air_herd_free_0_2, %{{.*}})
// CHECK: aiex.npu.rtp_write(@__air_herd_rtp_0_2, 0, %{{.*}}) : i32
// CHECK-NEXT: aiex.set_lock(%__air_herd_lock_0_2, %[[ONE]])
// CHECK: aiex.dma_start_task
// CHECK-NOT: air.herd_free

module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_free_0_2 = aie.lock(%tile_0_2, 1) {init = 1 : i32, sym_name = "__air_herd_free_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", air.reruns, link_with = "kernel.o"}
  } {sym_name = "seg"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @in_loop(%arg0: memref<256xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    scf.for %w = %c0 to %c4 step %c1 {
      %p = airrt.segment_load "seg" : i64
      %wi = arith.index_cast %w : index to i64
      %off = arith.muli %wi, %c64_i64 : i64
      %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<256xi32>) : !airrt.event
      %v = arith.index_cast %w : index to i32
      %h = airrt.herd_load "herd_0" (%v) {segment_name = "seg"} : (i32) -> i64
      airrt.wait_all %f {"air.launch_end"}
    }
    return
  }
}

// -----

// A core without one runs its herd once: its arm is written without a wait.

// CHECK-LABEL: aie.runtime_sequence @once
// CHECK-NOT: aiex.npu.maskpoll
// CHECK: aiex.npu.rtp_write(@__air_herd_rtp_0_2, 0, %{{.*}}) : i32
// CHECK: aiex.set_lock(%__air_herd_lock_0_2, %{{.*}})

module {
  aie.device(npu2) @segment_0 {
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "segment_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @once() {
    %p = airrt.segment_load "segment_0" : i64
    %c5_i32 = arith.constant 5 : i32
    %h = airrt.herd_load "herd_0" (%c5_i32) {segment_name = "segment_0"} : (i32) -> i64
    return
  }
}
