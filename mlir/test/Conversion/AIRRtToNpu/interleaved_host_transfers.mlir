//===- interleaved_host_transfers.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" -split-input-file %s | FileCheck %s

// A loop sending two buffers in turn on one channel, each stepping 64
// elements a trip, is one task: the two descriptors chained, run once per
// trip, each stepping by its own amount. The task is awaited where the loop
// was waited on.

// CHECK-LABEL: aie.runtime_sequence @one_loop_sequence
// CHECK-NOT: scf.for
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aie.dma_bd(%arg0 : memref<4096xi32> offset = 128 len = 64 sizes = [4, 1, 1, 64] strides = [64, 0, 0, 1])
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%arg1 : memref<4096xi32> offset = 256 len = 64 sizes = [4, 1, 1, 64] strides = [64, 0, 0, 1])
// CHECK: aie.end
// CHECK: } {issue_token = true, repeat_count = 3 : i32}
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK: aiex.dma_await_task(%[[T]])
// CHECK-NOT: aiex.dma_free_task(%[[T]])
// CHECK-NOT: air.interleaved_transfers
module {
  aie.device(npu2) @one_loop {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "one_loop"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "one_loop"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @one_loop_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "one_loop" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "one_loop"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %step = arith.muli %ki, %c64_i64 : i64
      %oa = arith.addi %step, %c128_i64 : i64
      %ob = arith.addi %step, %c256_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %oa], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %ob], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Two such loops in turn on one channel: the second chain is configured only
// once the first has finished, so the channel holds one chain's descriptors
// at a time.

// CHECK-LABEL: aie.runtime_sequence @two_loops_sequence
// CHECK: %[[T1:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aiex.dma_start_task(%[[T1]])
// CHECK-NEXT: aiex.dma_await_task(%[[T1]])
// CHECK: %[[T2:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aiex.dma_start_task(%[[T2]])
// CHECK-NOT: aiex.dma_await_task(%[[T1]])
// CHECK: aiex.dma_await_task(%[[T2]])
module {
  aie.device(npu2) @two_loops {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "two_loops"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "two_loops"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @two_loops_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %arg2: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "two_loops" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "two_loops"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r1 = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %c = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b, %c : !airrt.event
      scf.yield %w : !airrt.event
    }
    %r2 = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o0 = arith.muli %ki, %c64_i64 : i64
      %o = arith.addi %o0, %c1024_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %c = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b, %c : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r1, %r2 {"air.launch_end"}
    return
  }
}

// -----

// Transfers on two channels take no turns: the loop stays, one task per
// transfer.

// CHECK-LABEL: aie.runtime_sequence @two_channels_sequence
// CHECK: scf.for
// CHECK: aiex.dma_configure_task_for @in0 {
// CHECK-NOT: aie.next_bd
// CHECK: aiex.dma_configure_task_for @in1 {
// CHECK-NOT: aie.next_bd
// CHECK: aiex.dma_free_task
module {
  aie.device(npu2) @two_channels {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @in1(%tile_0_0, MM2S, 1)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "two_channels"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "two_channels"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @two_channels_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "two_channels" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "two_channels"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// A loop over programs around the turns: each trip's chain waits, before it
// is configured, for the previous trip's to finish.

// CHECK-LABEL: aie.runtime_sequence @per_program_sequence
// CHECK: %[[FIRST:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aie.next_bd
// CHECK: aiex.dma_start_task(%[[FIRST]])
// CHECK: scf.for %{{.*}} iter_args(%[[PREV:[a-z0-9_]+]] = %[[FIRST]]
// CHECK: aiex.dma_await_task(%[[PREV]])
// CHECK-NEXT: aiex.dma_free_task(%[[PREV]])
// CHECK-NEXT: %[[T:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK-NOT: aiex.dma_await_task(%[[PREV]])
// CHECK: scf.yield %[[T]]
// CHECK: aiex.dma_await_task
module {
  aie.device(npu2) @per_program {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "per_program"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "per_program"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @per_program_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c256_i64 = arith.constant 256 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "per_program" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "per_program"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %pg = %c0 to %c4 step %c1 iter_args(%prevp = %e0) -> (!airrt.event) {
      %pi = arith.index_cast %pg : index to i64
      %base = arith.muli %pi, %c256_i64 : i64
      %s = airrt.wait_all %prevp : !airrt.event
      %rk = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %s) -> (!airrt.event) {
        %ki = arith.index_cast %k : index to i64
        %o0 = arith.muli %ki, %c64_i64 : i64
        %o = arith.addi %base, %o0 : i64
        %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
        %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
        %w = airrt.wait_all %prev, %a, %b : !airrt.event
        scf.yield %w : !airrt.event
      }
      scf.yield %rk : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}
