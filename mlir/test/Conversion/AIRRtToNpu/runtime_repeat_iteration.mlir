//===- runtime_repeat_iteration.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu %s --split-input-file | FileCheck %s --check-prefix=TXN
// RUN: air-opt -airrt-to-npu="output-elf=true" %s --split-input-file | FileCheck %s --check-prefix=ELF

// A runtime number of 16x128 tiles, 8192 elements apart: the task repeats a
// runtime number of times and the BD's iteration steps each run, wrapping at
// the most runs the buffer holds (8). A full ELF instead takes the runs as
// the BD's length from the scratchpad, its outermost addressing dimension
// stepping by the tiles' stride. Either way the host keeps the count within
// the runs the buffer holds.

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 8>}
// TXN-LABEL: aie.runtime_sequence @steps
// TXN: aiex.dma_configure_task_for @airMemcpyId2 repeat
// TXN: aie.dma_bd(%{{.*}} : memref<8x64x128xbf16> offset = 0 len = 2048 sizes = [8, 1, 16, 128] strides = [8192, 8192, 128, 1])

// ELF: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 8>}
// ELF: aiex.scratchpad_parameter @__air_param_arglen_1 : i32
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<8x64x128xbf16> offset = 0 len = 0 sizes = [8, 16, 128] strides = [8192, 128, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 2048 : i32}
// ELF-NEXT: aie.end
// ELF-NEXT: }
// ELF-NEXT: aiex.dma_start_task(%{{.*}})
// ELF-NOT: repeat_parameter

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @steps(%arg0: memref<8x64x128xbf16>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c16_i64 = arith.constant 16 : i64
    %c128_i64 = arith.constant 128 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c16_i64, %c128_i64], [%c8192_i64, %c8192_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<8x64x128xbf16>)
    return
  }
}

// -----

// A runtime-length run of 2048-element blocks in each of 8 rows 8192 apart:
// one linear BD whose iteration steps the rows, repeated 8 times. A full ELF
// takes the whole length from its parameter, the argument itself (each
// iteration moves it, none included), as rows of 1024 elements (the shim DMA
// takes no iteration over a dimensionless BD). The host keeps the last row's
// run inside the buffer.

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 2048, 0, 8192>}
// TXN-LABEL: aie.runtime_sequence @rows
// TXN: aie.dma_bd(%{{.*}} : memref<8x64x128xbf16> offset = 0 len = %{{.*}}) {iteration = #aie.bd_iteration<size = 8, stride = 8192, current = 0>}
// TXN: } {repeat_count = 7 : i32}

// ELF: module attributes {air.ctrl_bounds = array<i64: 1, 2048, 0, 8192>}
// ELF: aiex.scratchpad_parameter @__air_param_arglen_1 : i32
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<8x64x128xbf16> offset = 0 len = 0 sizes = [8, 1024] strides = [1024, 1]) {iteration = #aie.bd_iteration<size = 8, stride = 8192, current = 0>, length_parameter = @__air_param_arglen_1, length_unit = 2048 : i32}
// ELF: } {repeat_count = 7 : i32}

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @rows(%arg0: memref<8x64x128xbf16>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c8_i64 = arith.constant 8 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c8_i64, %n, %c2048_i64], [%c0_i64, %c8192_i64, %c2048_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<8x64x128xbf16>)
    return
  }
}

// -----

// The buffer holds 128 runs, more than a shim BD iterates: the iteration's
// limit bounds the runtime count (also where a full ELF lengthens the BD).

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 63>}
// TXN-LABEL: aie.runtime_sequence @many
// TXN: aie.dma_bd(%{{.*}} : memref<128x64x128xbf16> offset = 0 len = 2048 sizes = [63, 1, 16, 128] strides = [8192, 8192, 128, 1])

// ELF: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 63>}
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<128x64x128xbf16> offset = 0 len = 0 sizes = [63, 16, 128] strides = [8192, 128, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 2048 : i32}

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @many(%arg0: memref<128x64x128xbf16>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c16_i64 = arith.constant 16 : i64
    %c128_i64 = arith.constant 128 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c16_i64, %c128_i64], [%c8192_i64, %c8192_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<128x64x128xbf16>)
    return
  }
}

// -----

// A pattern of fewer than four dimensions comes padded with an outer unit
// dimension: the runtime size inside it is still the outermost.

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 8>}
// TXN-LABEL: aie.runtime_sequence @padded
// TXN: aiex.dma_configure_task_for @airMemcpyId2 repeat
// TXN: aie.dma_bd(%{{.*}} : memref<8x1x128xi32> offset = 0 len = 64 sizes = [8, 1, 1, 64] strides = [128, 0, 128, 1])

// ELF: aiex.scratchpad_parameter @__air_param_arglen_1 : i32
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<8x1x128xi32> offset = 0 len = 0 sizes = [8, 1, 64] strides = [128, 64, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 64 : i32}

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @padded(%arg0: memref<8x1x128xi32>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %n, %c1_i64, %c64_i64], [%c0_i64, %c128_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<8x1x128xi32>)
    return
  }
}

// -----

// A static offset of one run plus a runtime one: the runs start no earlier
// than the static part, so one fewer fits.

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 7>}
// TXN-LABEL: aie.runtime_sequence @offset
// TXN: aie.dma_bd(%{{.*}} : memref<1024xi32> offset = %{{.*}} len = 64 sizes = [7, 1, 1, 64] strides = [128, 128, 128, 1])

// ELF: module attributes {air.ctrl_bounds = array<i64: 1, 1, 0, 7>}
// ELF: aie.dma_bd(%{{.*}} : memref<1024xi32> offset = 128 len = 0 sizes = [7, 1, 64] strides = [128, 64, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 64 : i32, offset_parameter = @__air_param_argoff_2}

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @offset(%arg0: memref<1024xi32>, %n: i64, %o: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c1_i64, %c0_i64, %o], [%n, %c1_i64, %c1_i64, %c64_i64], [%c128_i64, %c128_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<1024xi32>)
    return
  }
}

// -----

// In a rolled loop, a runtime-length run of each of 4 rows that picks between
// two arguments by the iteration: one task per choice, each BD's length its
// argument's, and the host bounding both arguments.

// TXN: module attributes {air.ctrl_bounds = array<i64: 1, 1024, 0, 262144, 2, 1024, 0, 262144>}
// TXN-LABEL: aie.runtime_sequence @seli

// ELF: module attributes {air.ctrl_bounds = array<i64: 1, 1024, 0, 262144, 2, 1024, 0, 262144>}
// ELF: scf.if
// ELF: aie.dma_bd({{.*}} offset = 0 len = 0 sizes = [256, 1024] strides = [1024, 1]) {iteration = #aie.bd_iteration<size = 4, stride = 262144, current = 0>, length_parameter = @__air_param_arglen_1, length_unit = 1024 : i32}
// ELF: } else {
// ELF: aie.dma_bd({{.*}} offset = 0 len = 0 sizes = [256, 1024] strides = [1024, 1]) {iteration = #aie.bd_iteration<size = 4, stride = 262144, current = 0>, length_parameter = @__air_param_arglen_2, length_unit = 1024 : i32}

module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "seg_seli"}
  func.func @seli(%arg0: memref<1048576xbf16>, %a: i64, %b: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c4_i64 = arith.constant 4 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c262144_i64 = arith.constant 262144 : i64
    %p = airrt.segment_load "seg_seli" : i64
    scf.for %i = %c0 to %c4 step %c1 {
      %is2 = arith.cmpi eq, %i, %c2 : index
      %n = arith.select %is2, %a, %b : i64
      %e = airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c4_i64, %n, %c1024_i64], [%c0_i64, %c262144_i64, %c1024_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<1048576xbf16>) : !airrt.event
      airrt.wait_all %e
    }
    return
  }
}

// -----

// Runtime-many rows of 9216 i8 at a 36864-byte stride. A row is 2304 words,
// more than the innermost wrap holds, so a full ELF splits each row into 3 of
// 768 words; the length parameter then counts whole rows.

// TXN-LABEL: aie.runtime_sequence @long_rows
// TXN: aiex.dma_configure_task_for @airMemcpyId2 repeat

// ELF: aiex.scratchpad_parameter @__air_param_arglen_1 : i32
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<589824xi8> offset = 0 len = 0 sizes = [16, 3, 3072] strides = [36864, 3072, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 9216 : i32}
// ELF-NOT: repeat_parameter

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @long_rows(%arg0: memref<589824xi8>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c9216_i64 = arith.constant 9216 : i64
    %c36864_i64 = arith.constant 36864 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c1_i64, %c9216_i64], [%c36864_i64, %c36864_i64, %c9216_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<589824xi8>)
    return
  }
}

// -----

// Each run is two 16x128 tiles 8192 elements apart: with the runs' own step
// that is one dimension more than a BD addresses beside the length, so a full
// ELF keeps the repeat parameter.

// ELF: aiex.scratchpad_parameter @__air_param_argrep_1_x1_m1 : i32
// ELF: aie.runtime_sequence @segment0_sequence
// ELF: aie.dma_bd(%{{.*}} : memref<16x64x128xbf16> offset = 0 len = 4096 sizes = [8, 2, 16, 128] strides = [16384, 8192, 128, 1])
// ELF: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_1_x1_m1}

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @two_tiles(%arg0: memref<16x64x128xbf16>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c2_i32 = arith.constant 2 : i32
    %c16_i64 = arith.constant 16 : i64
    %c128_i64 = arith.constant 128 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %c16384_i64 = arith.constant 16384 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c2_i64, %c16_i64, %c128_i64], [%c16384_i64, %c8192_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<16x64x128xbf16>)
    return
  }
}

// -----

// A packet-flow transfer: each run is a packet, so a full ELF keeps the
// runs as repeats.

// ELF: aie.runtime_sequence @segment0_sequence
// ELF-NOT: length_parameter
// ELF: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_1_x1_m1}
// ELF: aie.runtime_sequence @packet_runs

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @packet_runs(%arg0: memref<16x64x128xbf16>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c16_i64 = arith.constant 16 : i64
    %c128_i64 = arith.constant 128 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c16_i64, %c128_i64], [%c8192_i64, %c8192_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2, packet = #aie.packet_info<pkt_id = 1>} : (i32, i64, i64, memref<16x64x128xbf16>)
    return
  }
}

// -----

// A run of one i32 is less than the 16 bytes a length unit must be.

// ELF: aie.runtime_sequence @segment0_sequence
// ELF-NOT: length_parameter
// ELF: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_1_x1_m1}
// ELF: aie.runtime_sequence @word_runs

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @word_runs(%arg0: memref<64xi32>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c2_i64 = arith.constant 2 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c1_i64, %c1_i64], [%c2_i64, %c2_i64, %c1_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<64xi32>)
    return
  }
}

// -----

// Two rows of 9216 i8 a run: the row is more than the innermost wrap holds,
// and the BD has no dimension left to split it into.

// ELF: aie.runtime_sequence @segment0_sequence
// ELF-NOT: length_parameter
// ELF: aiex.dma_start_task(%{{.*}}) {repeat_parameter = @__air_param_argrep_1_x1_m1}
// ELF: aie.runtime_sequence @wide_rows

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%t, MM2S, 0)
  } {sym_name = "segment0"}
  func.func @wide_rows(%arg0: memref<589824xi8>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c2_i64 = arith.constant 2 : i64
    %c9216_i64 = arith.constant 9216 : i64
    %c36864_i64 = arith.constant 36864 : i64
    %p = airrt.segment_load "segment0" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%n, %c1_i64, %c2_i64, %c9216_i64], [%c36864_i64, %c36864_i64, %c9216_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<589824xi8>)
    return
  }
}
