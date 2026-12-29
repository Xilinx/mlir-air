//===- carried_transfer_events_elf.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" %s | FileCheck %s

// On the full-ELF path the launch's end waits for the transfers no wait names
// yet; a transfer the loop carries is waited on by its next trip (and after the
// loop), not again at the end of its own trip.

// CHECK-LABEL: aie.runtime_sequence @seg_sequence
// CHECK:       scf.for %{{.*}} iter_args(%[[PREV:.*]] = %{{.*}}) -> (index) {
// CHECK:         %[[D:.*]] = aiex.dma_configure_task_for @out0
// CHECK-NOT:     aiex.dma_await_task(%[[D]])
// CHECK:         aiex.dma_await_task(%[[PREV]])
// CHECK-NOT:     aiex.dma_await_task(%[[D]])
// CHECK:         scf.yield %[[D]] : index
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
      %d = airrt.dma_memcpy_nd(%drain, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      airrt.wait_all %prev
      scf.yield %d : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}
