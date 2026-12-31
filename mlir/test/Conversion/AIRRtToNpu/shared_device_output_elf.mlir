//===- shared_device_output_elf.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -airrt-to-npu="output-elf=true" | FileCheck %s

// Two funcs drive one device (segments of one name: one configuration, two
// runtime sequences). The first func's sequence is named after the device, the
// second's after the device and the func; the main device has one sequence per
// func, each configuring the device and running its own. Each sequence's
// runtime offset has a parameter of its own (named by the sequence too): its
// argument numbers are its own, and so are the bounds of its tasks.

// CHECK-DAG: aiex.scratchpad_parameter @__air_param_segment_0_sequence_argoff_1 : i32
// CHECK-DAG: aiex.scratchpad_parameter @__air_param_segment_0_op_b_sequence_argoff_1 : i32
// CHECK-LABEL: aie.device(npu2) @segment_0
// CHECK: aie.runtime_sequence @segment_0_sequence(
// CHECK: offset_parameter = @__air_param_segment_0_sequence_argoff_1
// CHECK: aie.runtime_sequence @segment_0_op_b_sequence(
// CHECK: offset_parameter = @__air_param_segment_0_op_b_sequence_argoff_1
// CHECK: aie.device(npu2) {
// CHECK: aie.runtime_sequence @op_a(
// CHECK: aiex.run @segment_0_sequence(
// CHECK: aie.runtime_sequence @op_b(
// CHECK: aiex.run @segment_0_op_b_sequence(
// The device both funcs drive can stay configured across their dispatches:
// configure it and keep it, tear it down, and run each func on it.
// CHECK: aie.runtime_sequence @cfg_segment_0(
// CHECK-NEXT: aiex.configure @segment_0 {
// CHECK-NEXT: } {keep}
// CHECK: aie.runtime_sequence @td_segment_0() {
// CHECK-NEXT: aiex.npu.write_teardown @segment_0 {resident}
// CHECK: aie.runtime_sequence @run_op_a(
// CHECK-NEXT: aiex.configure @segment_0 {
// CHECK-NEXT: aiex.run @segment_0_sequence(
// CHECK: } {resident}
// CHECK: aie.runtime_sequence @run_op_b(
// CHECK-NEXT: aiex.configure @segment_0 {
// CHECK-NEXT: aiex.run @segment_0_op_b_sequence(
// CHECK: } {resident}

module {
  aie.device(npu2) @segment_0 {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    aie.shim_dma_allocation @airMemcpyId1(%tile_0_0, MM2S, 0)
  }
  airrt.module_metadata {
    airrt.segment_metadata attributes {dma_allocations = [], sym_name = "segment_0"} {
      airrt.herd_metadata {dma_allocations = [{channel = 0 : i64, col = 0 : i64, id = 1 : i64, location = 0 : i64, row = 0 : i64}], loc_x = 0 : i64, loc_y = 2 : i64, size_x = 1 : i64, size_y = 1 : i64, sym_name = "herd_0"}
    }
  }
  func.func @op_a(%arg0: memref<64xi32>, %off: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c1_i32 = arith.constant 1 : i32
    affine.for %arg2 = 0 to 1 {
      %0 = airrt.segment_load "segment_0" : i64
      %1 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c32_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @airMemcpyId1} : (i32, i64, i64, memref<64xi32>) : !airrt.event
      %2 = airrt.wait_all %1 : !airrt.event
    } {affine_opt_label = "tiling"}
    return
  }
  func.func @op_b(%arg0: memref<64xi32>, %off: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c32_i64 = arith.constant 32 : i64
    %c1_i32 = arith.constant 1 : i32
    affine.for %arg2 = 0 to 1 {
      %0 = airrt.segment_load "segment_0" : i64
      %1 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %off], [%c1_i64, %c1_i64, %c1_i64, %c32_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @airMemcpyId1} : (i32, i64, i64, memref<64xi32>) : !airrt.event
      %2 = airrt.wait_all %1 : !airrt.event
    } {affine_opt_label = "tiling"}
    return
  }
}
