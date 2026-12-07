//===- single_device_emit_main_npu3.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// single_device_emit_main.mlir on npu3: the single device is not wrapped in a
// separate @main device. It is named @main itself, and its runtime sequence
// keeps the function's name.

// RUN: air-opt %s -airrt-to-npu="output-elf=true" --split-input-file | FileCheck %s
// The device sym_name is only visible in the generic form: the AIE
// assembly printer elides it when it is the default ("main").
// RUN: air-opt %s -airrt-to-npu="output-elf=true" --split-input-file --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// Top-level module is preserved.
// CHECK-LABEL: module
// Exactly one device, and the runtime sequence keeps the original
// function name (no _sequence suffix) so "main:<instance>" resolves.
// CHECK: aie.device(npu3)
// CHECK:   aie.runtime_sequence @single_launch_npu3

// The device is renamed to @main rather than wrapped in one.
// GENERIC: "aie.device"() <{device = {{[0-9]+}} : i32, sym_name = "main"}>
// GENERIC: "aie.runtime_sequence"() <{sym_name = "single_launch_npu3"}>

// No second aie.device wrapper, no aiex.configure / aiex.run.
// CHECK-NOT: aie.device
// CHECK-NOT: aiex.configure
// CHECK-NOT: aiex.run

// No npu2-style synchronization between iterations.
// CHECK-NOT: aiex.npu.load_pdi
// CHECK-NOT: aiex.npu.dma_wait

module {
  aie.device(npu3) @segment_0 {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @airMemcpyId1(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @airMemcpyId2(%tile_0_0, S2MM, 0)
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "segment_0"} {
      airrt.herd_metadata {dma_allocations = [{channel = 0 : i64, col = 0 : i64, id = 1 : i64, location = 0 : i64, row = 0 : i64}], loc_x = 0 : i64, loc_y = 2 : i64, size_x = 1 : i64, size_y = 1 : i64, sym_name = "herd_0"}
    }
  }
  air.channel @channel_in [1, 1]
  air.channel @channel_out [1, 1]
  func.func @single_launch_npu3(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    affine.for %arg2 = 0 to 1 {
      %0 = airrt.segment_load "segment_0" : i64
      %1 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @airMemcpyId1} : (i32, i64, i64, memref<64xi32>) : !airrt.event
      %2 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<64xi32>) : !airrt.event
      %3 = airrt.wait_all %1, %2 : !airrt.event
    } {affine_opt_label = "tiling"}
    return
  }
}
