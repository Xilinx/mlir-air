//===- output_s2mm_first_offsets.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s | FileCheck %s

// A fused multi-iteration launch arms each iteration's output S2MM ahead of
// its first input feed (fused_multiiter_output_s2mm_first.mlir). Here the
// output's offset is computed after that feed, from an argument through a
// view (as air-to-std leaves a drain's offset): computed ahead of the feed
// too, so that the hoisted configure's descriptor uses a value defined
// before it.

// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: @feedIn
// CHECK: %[[OFF:.*]] = arith.trunci %{{.*}} : i64 to i32
// CHECK-NOT: @feedIn
// CHECK: %[[OUT:.*]] = aiex.dma_configure_task_for @outBack
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<64xi32> offset = %[[OFF]]
// CHECK-NOT: @feedIn
// CHECK: aiex.dma_start_task(%[[OUT]])
// CHECK-NEXT: aiex.dma_configure_task_for @feedIn

module {
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    aie.shim_dma_allocation @feedIn(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @outBack(%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @appendOut(%tile_0_0, S2MM, 1)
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

  func.func @ctrl(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %out = arith.constant 5 : i32
    %app = arith.constant 6 : i32

    // unrolled iteration 0
    %f0 = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %rtp0 = arith.constant 7 : i32
    %h0 = airrt.herd_load "herd_0" (%rtp0) {segment_name = "seg"} : (i32) -> i64
    %ni = arith.index_cast %n : i64 to index
    %view = memref.reinterpret_cast %arg1 to offset: [%ni], sizes: [64], strides: [1]
        : memref<64xi32> to memref<64xi32, strided<[1], offset: ?>>
    %base, %o, %sz, %st = memref.extract_strided_metadata %view
        : memref<64xi32, strided<[1], offset: ?>> -> memref<i32>, index, index, index
    %off = arith.index_cast %o : index to i64
    %o0 = airrt.dma_memcpy_nd(%out, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @outBack} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %o0 {"air.launch_end"}

    // unrolled iteration 1
    %f1 = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    %rtp1 = arith.constant 9 : i32
    %h1 = airrt.herd_load "herd_0" (%rtp1) {segment_name = "seg"} : (i32) -> i64
    %o1 = airrt.dma_memcpy_nd(%out, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @outBack} : (i32, i64, i64, memref<64xi32>) : !airrt.event
    airrt.wait_all %o1 {"air.launch_end"}

    %p = airrt.segment_load "seg" : i64
    return
  }
}
