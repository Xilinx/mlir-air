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

// -----

// A wait in the body on a transfer from before the loop (a drain the trip
// reads back, say) stays where it is: the loop is not folded.

// CHECK-LABEL: aie.runtime_sequence @outer_wait_sequence
// CHECK: scf.for
// CHECK: aiex.dma_await_task
// CHECK-NOT: aie.next_bd
module {
  aie.device(npu2) @outer_wait {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "outer_wait"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "outer_wait"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @outer_wait_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>, %arg2: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "outer_wait" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "outer_wait"} : () -> i64
    %d = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @out0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      airrt.wait_all %d
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// A transfer from a view made in the body: the loop is not folded.

// CHECK-LABEL: aie.runtime_sequence @local_view_sequence
// CHECK: scf.for
// CHECK-NOT: aie.next_bd
module {
  aie.device(npu2) @local_view {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "local_view"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "local_view"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @local_view_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "local_view" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "local_view"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      %v = memref.cast %arg1 : memref<4096xi32> to memref<?xi32>
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %v[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<?xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// A transfer that repeats its block (a stride-0 dimension of 2) each trip:
// its task would repeat twice as often as the other's, which a chain cannot
// do. The loop is not folded.

// CHECK-LABEL: aie.runtime_sequence @inner_repeat_sequence
// CHECK: scf.for
// CHECK-NOT: aie.next_bd
module {
  aie.device(npu2) @inner_repeat {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "inner_repeat"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "inner_repeat"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @inner_repeat_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "inner_repeat" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "inner_repeat"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c2_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Each trip moves further than a descriptor's stride reaches: the loop is
// not folded.

// CHECK-LABEL: aie.runtime_sequence @far_step_sequence
// CHECK: scf.for
// CHECK-NOT: aie.next_bd
module {
  aie.device(npu2) @far_step {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "far_step"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "far_step"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @far_step_host(%arg0: memref<16777216xi32>, %arg1: memref<16777216xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "far_step" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "far_step"} : () -> i64
    %far = arith.constant 4194304 : i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c2 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %far : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16777216xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16777216xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Two devices name a shim allocation alike, one for a drain, one for a
// feed. The loop of the second device is resolved in its own device.

// CHECK-LABEL: aie.runtime_sequence @second_host
// CHECK: aiex.dma_configure_task_for @in0 {
// CHECK: aie.next_bd
module {
  aie.device(npu2) @first {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "first"}
  aie.device(npu2) @second {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "second"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "first"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
    airrt.segment_metadata attributes {sym_name = "second"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @second_host(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c64_i64 = arith.constant 64 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "second" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "second"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c4 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %ki = arith.index_cast %k : index to i64
      %o = arith.muli %ki, %c64_i64 : i64
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<4096xi32>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Pieces of one buffer re-sent every trip (no advance): the rows of a block
// that lie further apart than a descriptor's stride reaches. One task
// chaining the four descriptors, repeated once per trip, instead of 28 tasks.

// CHECK-LABEL: aie.runtime_sequence @pieces_sequence
// CHECK-NOT: scf.for
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK: aie.dma_bd(%arg0 : memref<16x256x4608xi8> offset = 0 len = 239616
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%arg0 : memref<16x256x4608xi8> offset = 4718592 len = 239616
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%arg0 : memref<16x256x4608xi8> offset = 9437184 len = 239616
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%arg0 : memref<16x256x4608xi8> offset = 14155776 len = 239616
// CHECK: aie.end
// CHECK: } {issue_token = true, repeat_count = 6 : i32}
// CHECK: aiex.dma_start_task(%[[T]])
// CHECK-NOT: aiex.dma_configure_task_for
// CHECK: aiex.dma_await_task(%[[T]])
module {
  aie.device(npu2) @pieces {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "pieces"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "pieces"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @pieces_host(%arg0: memref<16x256x4608xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c239616_i64 = arith.constant 239616 : i64
    %o1 = arith.constant 4718592 : i64
    %o2 = arith.constant 9437184 : i64
    %o3 = arith.constant 14155776 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "pieces" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "pieces"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c7 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %a = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16x256x4608xi8>) : !airrt.event
      %b = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o1], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16x256x4608xi8>) : !airrt.event
      %c = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o2], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16x256x4608xi8>) : !airrt.event
      %d = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o3], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<16x256x4608xi8>) : !airrt.event
      %w = airrt.wait_all %prev, %a, %b, %c, %d : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Eight pieces a trip on a shim tile whose two other channels hold at most
// four tasks each: the chain of eight BDs fits the tile's sixteen.

// CHECK-LABEL: aie.runtime_sequence @room_sequence
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @in0 {
// CHECK-COUNT-7: aie.next_bd
// CHECK: } {issue_token = true, repeat_count = 6 : i32}
// CHECK-NOT: aiex.dma_configure_task_for @in0
module {
  aie.device(npu2) @room {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 1)
    aie.shim_dma_allocation @in1(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "room"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "room"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @room_host(%arg0: memref<32x312x4608xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c239616_i64 = arith.constant 239616 : i64
    %o0 = arith.constant 0 : i64
    %o1 = arith.constant 5750784 : i64
    %o2 = arith.constant 11501568 : i64
    %o3 = arith.constant 17252352 : i64
    %o4 = arith.constant 23003136 : i64
    %o5 = arith.constant 28753920 : i64
    %o6 = arith.constant 34504704 : i64
    %o7 = arith.constant 40255488 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "room" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "room"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c7 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %d0 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o0], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d1 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o1], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d2 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o2], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d3 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o3], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d4 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o4], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d5 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o5], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d6 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o6], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d7 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o7], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %w = airrt.wait_all %prev, %d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7 : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// With a third other channel on the tile there is room for four BDs only:
// the loop is not chained.

// CHECK-LABEL: aie.runtime_sequence @no_room_sequence
// CHECK-NOT: aie.next_bd
// CHECK: aie.end
module {
  aie.device(npu2) @no_room {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 1)
    aie.shim_dma_allocation @in1(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @out1(%tile_0_0, S2MM, 1)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "no_room"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "no_room"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @no_room_host(%arg0: memref<32x312x4608xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c239616_i64 = arith.constant 239616 : i64
    %o0 = arith.constant 0 : i64
    %o1 = arith.constant 5750784 : i64
    %o2 = arith.constant 11501568 : i64
    %o3 = arith.constant 17252352 : i64
    %o4 = arith.constant 23003136 : i64
    %o5 = arith.constant 28753920 : i64
    %o6 = arith.constant 34504704 : i64
    %o7 = arith.constant 40255488 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "no_room" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "no_room"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %r = scf.for %k = %c0 to %c7 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %d0 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o0], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d1 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o1], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d2 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o2], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d3 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o3], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d4 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o4], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d5 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o5], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d6 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o6], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %d7 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o7], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %w = airrt.wait_all %prev, %d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7 : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %r {"air.launch_end"}
    return
  }
}

// -----

// Two such loops on the two MM2S channels of one tile: as chains both would
// hold eight BDs at once, with the drain's four, 20 of 16. Each counts the
// other at its chain, so neither is chained.

// CHECK-LABEL: aie.runtime_sequence @two_long_sequence
// CHECK-NOT: aie.next_bd
// CHECK: aie.end
module {
  aie.device(npu2) @two_long {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @in0(%tile_0_0, MM2S, 1)
    aie.shim_dma_allocation @in1(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @out0(%tile_0_0, S2MM, 0)
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "two_long"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "two_long"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }
  func.func @two_long_host(%arg0: memref<32x312x4608xi8>, %arg1: memref<32x312x4608xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c239616_i64 = arith.constant 239616 : i64
    %o0 = arith.constant 0 : i64
    %o1 = arith.constant 5750784 : i64
    %o2 = arith.constant 11501568 : i64
    %o3 = arith.constant 17252352 : i64
    %o4 = arith.constant 23003136 : i64
    %o5 = arith.constant 28753920 : i64
    %o6 = arith.constant 34504704 : i64
    %o7 = arith.constant 40255488 : i64
    %id = arith.constant 4 : i32
    %p = airrt.segment_load "two_long" : i64
    %h = airrt.herd_load "herd_0" () {segment_name = "two_long"} : () -> i64
    %e0 = airrt.wait_all : !airrt.event
    %ra = scf.for %k = %c0 to %c7 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %a0 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o0], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a1 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o1], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a2 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o2], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a3 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o3], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a4 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o4], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a5 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o5], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a6 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o6], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %a7 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %o7], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in0} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %w = airrt.wait_all %prev, %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7 : !airrt.event
      scf.yield %w : !airrt.event
    }
    %rb = scf.for %k = %c0 to %c7 step %c1 iter_args(%prev = %e0) -> (!airrt.event) {
      %b0 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o0], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b1 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o1], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b2 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o2], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b3 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o3], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b4 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o4], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b5 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o5], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b6 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o6], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %b7 = airrt.dma_memcpy_nd(%id, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %o7], [%c1_i64, %c1_i64, %c1_i64, %c239616_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @in1} : (i32, i64, i64, memref<32x312x4608xi8>) : !airrt.event
      %w = airrt.wait_all %prev, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7 : !airrt.event
      scf.yield %w : !airrt.event
    }
    airrt.wait_all %ra, %rb {"air.launch_end"}
    return
  }
}
