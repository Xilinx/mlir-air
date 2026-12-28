//===- multi_device_split.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu -canonicalize -cse --split-input-file %s | FileCheck %s

// Test: Multiple air.launch regions with separate aie.devices.
// Each device should get its own runtime_sequence with only the DMAs
// that belong to that device. A main orchestration device is created
// with aiex.configure and aiex.run ops.

// CHECK: aie.device(npu1_1col) @add_two
// CHECK:   aie.shim_dma_allocation @air_channel_in_add_two
// CHECK:   aie.shim_dma_allocation @air_channel_out_add_two
// CHECK:   aie.runtime_sequence @add_two_sequence(%[[ARG0:.*]]: memref<512xi32>)
// CHECK:     aiex.dma_configure_task_for @air_channel_in_add_two
// CHECK:     aiex.dma_start_task
// CHECK:     aiex.dma_configure_task_for @air_channel_out_add_two
// CHECK:     aiex.dma_start_task

// CHECK: aie.device(npu1_1col) @add_three
// CHECK:   aie.shim_dma_allocation @air_channel_in_add_three
// CHECK:   aie.shim_dma_allocation @air_channel_out_add_three
// CHECK:   aie.runtime_sequence @add_three_sequence(%{{.*}}: memref<512xi32>)
// CHECK:     aiex.dma_configure_task_for @air_channel_in_add_three
// CHECK:     aiex.dma_start_task
// CHECK:     aiex.dma_configure_task_for @air_channel_out_add_three
// CHECK:     aiex.dma_start_task

// CHECK: aie.device(npu1_1col)
// CHECK:   aie.runtime_sequence @reconfigure_example(%[[MAIN_ARG0:.*]]: memref<512xi32>)
// CHECK:     aiex.configure @add_two
// CHECK:       aiex.run @add_two_sequence(%[[MAIN_ARG0]]) : (memref<512xi32>)
// CHECK:     aiex.configure @add_three
// CHECK:       aiex.run @add_three_sequence(%[[MAIN_ARG0]]) : (memref<512xi32>)

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_add_two(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_add_two(%tile_0_0, S2MM, 0)
  } {sym_name = "add_two"}
  
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_add_three(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_add_three(%tile_0_0, S2MM, 0)
  } {sym_name = "add_three"}
  
  airrt.module_metadata {
  }
  
  func.func @reconfigure_example(%arg0: memref<512xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c4_i64 = arith.constant 4 : i64
    %c512_i64 = arith.constant 512 : i64
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    
    // First launch region - targets add_two device
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_add_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_add_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "add_two" : i64
    } {affine_opt_label = "tiling"}
    
    // Second launch region - targets add_three device
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_add_three} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_add_three} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "add_three" : i64
    } {affine_opt_label = "tiling"}
    
    return
  }
}

// -----

// Test: Mixed segment_load and herd_load in multi-launch.
// When one launch uses airrt.segment_load and another uses airrt.herd_load
// (bare herd, no segment wrapper), both should be identified as launch regions.

// CHECK-LABEL: aie.device(npu1_1col) @seg_device
// CHECK:   aie.shim_dma_allocation @air_channel_in_seg
// CHECK:   aie.shim_dma_allocation @air_channel_out_seg
// CHECK:   aie.runtime_sequence @seg_device_sequence(%[[ARG0:.*]]: memref<512xi32>)
// CHECK:     aiex.dma_configure_task_for @air_channel_in_seg
// CHECK:     aiex.dma_start_task
// CHECK:     aiex.dma_configure_task_for @air_channel_out_seg
// CHECK:     aiex.dma_start_task

// CHECK: aie.device(npu1_1col) @herd_device
// CHECK:   aie.shim_dma_allocation @air_channel_in_herd
// CHECK:   aie.shim_dma_allocation @air_channel_out_herd
// CHECK:   aie.runtime_sequence @herd_device_sequence(%{{.*}}: memref<512xi32>)
// CHECK:     aiex.dma_configure_task_for @air_channel_in_herd
// CHECK:     aiex.dma_start_task
// CHECK:     aiex.dma_configure_task_for @air_channel_out_herd
// CHECK:     aiex.dma_start_task

// CHECK: aie.device(npu1_1col)
// CHECK:   aie.runtime_sequence @mixed_seg_herd(%[[MAIN_ARG0:.*]]: memref<512xi32>)
// CHECK:     aiex.configure @seg_device
// CHECK:       aiex.run @seg_device_sequence(%[[MAIN_ARG0]]) : (memref<512xi32>)
// CHECK:     aiex.configure @herd_device
// CHECK:       aiex.run @herd_device_sequence(%[[MAIN_ARG0]]) : (memref<512xi32>)

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_seg(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_seg(%tile_0_0, S2MM, 0)
  } {sym_name = "seg_device"}

  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_herd(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_herd(%tile_0_0, S2MM, 0)
  } {sym_name = "herd_device"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "herd_device"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_device"}
    }
  }

  func.func @mixed_seg_herd(%arg0: memref<512xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c512_i64 = arith.constant 512 : i64
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32

    // First launch region - uses airrt.segment_load
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_seg} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_seg} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "seg_device" : i64
    } {affine_opt_label = "tiling"}

    // Second launch region - uses airrt.herd_load (bare herd, no segment)
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_herd} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_herd} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %h = airrt.herd_load "herd_device" () {segment_name = "herd_device"} : () -> i64
    } {affine_opt_label = "tiling"}

    return
  }
}

// -----

// Test: two func.func, each split into its own devices. The main device holds
// a runtime_sequence per func, named after it (the ELF's kernel instances
// main:first and main:second, dispatched on their own in one hw_context).

// CHECK-LABEL: aie.device(npu1_1col) @a_one
// CHECK: aie.device(npu1_1col) @a_two
// CHECK: aie.device(npu1_1col) @b_one
// CHECK: aie.device(npu1_1col) @b_two
// CHECK: aie.device(npu1_1col)
// CHECK-NEXT: aie.runtime_sequence @first(%[[F:.*]]: memref<512xi32>)
// CHECK:     aiex.configure @a_one
// CHECK:       aiex.run @a_one_sequence(%[[F]])
// CHECK:     aiex.configure @a_two
// CHECK:       aiex.run @a_two_sequence(%[[F]])
// CHECK-NOT: aie.device
// CHECK:   aie.runtime_sequence @second(%[[S:.*]]: memref<512xi32>)
// CHECK:     aiex.configure @b_one
// CHECK:       aiex.run @b_one_sequence(%[[S]])
// CHECK:     aiex.configure @b_two
// CHECK:       aiex.run @b_two_sequence(%[[S]])
// CHECK-NOT: aie.device

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_a_one(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_a_one(%tile_0_0, S2MM, 0)
  } {sym_name = "a_one"}
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_a_two(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_a_two(%tile_0_0, S2MM, 0)
  } {sym_name = "a_two"}
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_b_one(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_b_one(%tile_0_0, S2MM, 0)
  } {sym_name = "b_one"}
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @air_channel_in_b_two(%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @air_channel_out_b_two(%tile_0_0, S2MM, 0)
  } {sym_name = "b_two"}

  airrt.module_metadata {
  }

  func.func @first(%arg0: memref<512xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c512_i64 = arith.constant 512 : i64
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_a_one} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_a_one} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "a_one" : i64
    } {affine_opt_label = "tiling"}
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_a_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_a_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "a_two" : i64
    } {affine_opt_label = "tiling"}
    return
  }

  func.func @second(%arg0: memref<512xi32>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c512_i64 = arith.constant 512 : i64
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_b_one} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_b_one} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "b_one" : i64
    } {affine_opt_label = "tiling"}
    affine.for %arg1 = 0 to 1 {
      %0 = airrt.dma_memcpy_nd(%c1_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_in_b_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      %1 = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c512_i64], [%c0_i64, %c0_i64, %c0_i64, %c0_i64]) {metadata = @air_channel_out_b_two} : (i32, i64, i64, memref<512xi32>) : !airrt.event
      airrt.wait_all %0, %1
      %p = airrt.segment_load "b_two" : i64
    } {affine_opt_label = "tiling"}
    return
  }
}
