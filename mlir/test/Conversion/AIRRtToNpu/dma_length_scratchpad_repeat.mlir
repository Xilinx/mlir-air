//===- dma_length_scratchpad_repeat.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" -canonicalize --split-input-file %s | FileCheck %s --check-prefix=ELF

// A runtime count of strided steps under a repeat, in a full ELF (see the
// @steps case of dma_length_scratchpad.mlir). A BD word computed at dispatch
// (the C++ TXN target) has no form for it: the runtime size is neither the
// outermost nor over a contiguous run.

// A runtime count of 64-element rows 128 apart, read 3 times (an outer
// dimension of stride 0). The repeat count takes the outer dimension; the
// length parameter, the rows, so the count may be zero.

// ELF-LABEL: aie.runtime_sequence @seg_rrows_sequence
// ELF:         aie.dma_bd(%{{.*}} : memref<65536xi8> offset = 0 len = 0 sizes = [512, 64] strides = [128, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 64 : i32}
// ELF:       } {repeat_count = 2 : i32}
module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "seg_rrows"}
  func.func @rrows(%arg0: memref<65536xi8>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i64 = arith.constant 3 : i64
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %p = airrt.segment_load "seg_rrows" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c3_i64, %n, %c64_i64], [%c0_i64, %c0_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<65536xi8>)
    return
  }
}

// -----

// The runtime size an affine.apply of the argument, as a DSL's slice bound
// builds it (twice the argument): read as a multiply, so its parameter holds
// the argument and the unit doubles.

// ELF-LABEL: aie.runtime_sequence @seg_apply_sequence
// ELF:         aie.dma_bd(%{{.*}} : memref<65536xi8> offset = 0 len = 0 sizes = [512, 64] strides = [128, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 128 : i32}
// ELF:       } {repeat_count = 2 : i32}
module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "seg_apply"}
  func.func @apply(%arg0: memref<65536xi8>, %n: i32) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i64 = arith.constant 3 : i64
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %ni = arith.index_cast %n : i32 to index
    %two = affine.apply affine_map<()[s0] -> (s0 * 2)>()[%ni]
    %sz = arith.index_cast %two : index to i64
    %p = airrt.segment_load "seg_apply" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c3_i64, %sz, %c64_i64], [%c0_i64, %c0_i64, %c128_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<65536xi8>)
    return
  }
}

// -----

// The runtime count inside a dimension that steps: 4 blocks 4096 apart, in
// each a runtime count of steps 1024 apart, each 4 rows of 128 elements, 256
// apart. The stepping dimension is the BD's iteration; the length parameter
// adds its steps on every one.

// ELF-LABEL: aie.runtime_sequence @seg_iter_sequence
// ELF:         aie.dma_bd(%{{.*}} : memref<65536xi8> offset = 0 len = 0 sizes = [52, 4, 128] strides = [1024, 256, 1]) {iteration = #aie.bd_iteration<size = 4, stride = 4096, current = 0>, length_parameter = @__air_param_arglen_1, length_unit = 512 : i32}
// ELF:       } {repeat_count = 3 : i32}
module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "seg_iter"}
  func.func @iter(%arg0: memref<65536xi8>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c4_i64 = arith.constant 4 : i64
    %c128_i64 = arith.constant 128 : i64
    %c256_i64 = arith.constant 256 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c4096_i64 = arith.constant 4096 : i64
    %p = airrt.segment_load "seg_iter" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c4_i64, %n, %c4_i64, %c128_i64], [%c4096_i64, %c1024_i64, %c256_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<65536xi8>)
    return
  }
}

// -----

// A runtime count of 8192-byte runs 16384 apart, read 3 times: a run is past
// the innermost wrap (2048 words), so each step goes as 4 rows of 2048 bytes.

// ELF-LABEL: aie.runtime_sequence @seg_long_sequence
// ELF:         aie.dma_bd(%{{.*}} : memref<262144xi8> offset = 0 len = 0 sizes = [16, 4, 2048] strides = [16384, 2048, 1]) {length_parameter = @__air_param_arglen_1, length_unit = 8192 : i32}
// ELF:       } {repeat_count = 2 : i32}
module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId2(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "seg_long"}
  func.func @long(%arg0: memref<262144xi8>, %n: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i32 = arith.constant 2 : i32
    %c3_i64 = arith.constant 3 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %c16384_i64 = arith.constant 16384 : i64
    %p = airrt.segment_load "seg_long" : i64
    airrt.dma_memcpy_nd(%c2_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c3_i64, %n, %c8192_i64], [%c0_i64, %c0_i64, %c16384_i64, %c1_i64]) {metadata = @airMemcpyId2} : (i32, i64, i64, memref<262144xi8>)
    return
  }
}
