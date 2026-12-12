//===- output_s2mm_first_sibling_ifs.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s | FileCheck %s

// A rolled multi-iteration launch whose wave picks its buffers by a run-time
// condition: the feeds are one scf.if, issued before the segment, and the
// output's gets a second scf.if on the same condition, after it. The two are
// one arm of the wave, so each arm arms its output S2MM ahead of its input
// feed, as it does when puts and gets share one scf.if. Armed after the feed's
// awaits, the output would leave the core blocked on a full output buffer
// while the feed waits for the core.

// Each arm starts its output before it configures its feed, and awaits
// nothing in between.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK: scf.for
// CHECK: scf.if
// CHECK: %[[OUT_T:.*]] = aiex.dma_configure_task_for @outBack
// CHECK-NOT: aiex.dma_await_task
// CHECK: aiex.dma_start_task(%[[OUT_T]])
// CHECK-NOT: aiex.dma_await_task
// CHECK: aiex.dma_configure_task_for @feedIn
// CHECK: } else {
// CHECK: %[[OUT_E:.*]] = aiex.dma_configure_task_for @outBack
// CHECK-NOT: aiex.dma_await_task
// CHECK: aiex.dma_start_task(%[[OUT_E]])
// CHECK-NOT: aiex.dma_await_task
// CHECK: aiex.dma_configure_task_for @feedIn
// CHECK: }
// CHECK-NOT: scf.if

module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @outBack(%tile_0_0, S2MM, 0)
    %mem_0_2 = aie.mem(%tile_0_2) {
      aie.end
    }
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>, %n: index, %n1: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %out = arith.constant 5 : i32
    %p = airrt.segment_load "seg" : i64
    scf.for %w = %c0 to %n step %c1 {
      %pair = arith.cmpi slt, %w, %n1 : index
      %e0 = scf.if %pair -> (!airrt.event) {
        %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
        scf.yield %f : !airrt.event
      } else {
        %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg2[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
        scf.yield %f : !airrt.event
      }
      %e1 = scf.if %pair -> (!airrt.event) {
        %o = airrt.dma_memcpy_nd(%out, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @outBack} : (i32, i64, i64, memref<64xi32>) : !airrt.event
        scf.yield %o : !airrt.event
      } else {
        %o = airrt.dma_memcpy_nd(%out, %c0_i64, %c0_i64, %arg3[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @outBack} : (i32, i64, i64, memref<64xi32>) : !airrt.event
        scf.yield %o : !airrt.event
      }
      airrt.wait_all %e0, %e1 {"air.launch_end"}
    }
    return
  }
}
