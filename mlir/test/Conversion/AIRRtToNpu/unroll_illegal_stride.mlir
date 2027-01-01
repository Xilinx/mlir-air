//===- unroll_illegal_stride.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu -split-input-file -verify-diagnostics %s | FileCheck %s

// A shim BD encodes each dim's stride in a 20-bit field (max 1048576). A dim
// whose stride exceeds it cannot be tiled away -- splitting the dim leaves the
// stride unchanged -- but if its wrap is small the transfer is equivalent to
// `wrap` BDs that fold the dim into their base offset.
//
// This is the region-major KV-cache append shape: the per-group dim strides by
// ATTN_MAXL*REGION_W, which crosses the field once the context is long enough,
// while the dim itself stays at one entry per KV group. Here stride 4194304
// (= 16384 * 256) with wrap 2 becomes two contiguous 256-element BDs whose
// offsets differ by exactly that stride (16383 and 16383 + 4194304).

// CHECK-LABEL: aie.device(npu1)
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 16383 len = 256 sizes = [256] strides = [1])
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 4210687 len = 256 sizes = [256] strides = [1])

module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, S2MM, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<268435456xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c256_i64 = arith.constant 256 : i64
    %c16383_i64 = arith.constant 16383 : i64
    %c4194304_i64 = arith.constant 4194304 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c16383_i64], [%c1_i64, %c1_i64, %c2_i64, %c256_i64], [%c0_i64, %c0_i64, %c4194304_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    return
  }
}

// -----

// A legal stride is left alone: the pass must be inert below the limit, so a
// build that does not need it is bit-identical to one from before the pass
// existed. Stride 1048576 is exactly at the bound and stays one strided BD.

// CHECK-LABEL: aie.device(npu1)
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 0 len = 512 sizes = [2, 256] strides = [1048576, 1])

module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, S2MM, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<268435456xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c256_i64 = arith.constant 256 : i64
    %c1048576_i64 = arith.constant 1048576 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c2_i64, %c256_i64], [%c0_i64, %c0_i64, %c1048576_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    return
  }
}

// -----

// A transfer that is waited on still folds. Its pieces are the one transfer the
// wait names, so the wait awaits every piece: an unawaited S2MM piece would be
// a missed completion token and a BD that is never freed.
//
// This is the shape the pass exists for -- the real KV append channels are
// waited -- so check the whole chain: both pieces are configured and awaited.

// CHECK-LABEL: aie.device(npu1)
// CHECK: %[[T0:.*]] = aiex.dma_configure_task_for @airMemcpyId4
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 16383 len = 256 sizes = [256] strides = [1])
// CHECK: %[[T1:.*]] = aiex.dma_configure_task_for @airMemcpyId4
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 4210687 len = 256 sizes = [256] strides = [1])
// CHECK-DAG: aiex.dma_await_task(%[[T0]])
// CHECK-DAG: aiex.dma_await_task(%[[T1]])

module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, S2MM, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<268435456xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c256_i64 = arith.constant 256 : i64
    %c16383_i64 = arith.constant 16383 : i64
    %c4194304_i64 = arith.constant 4194304 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c16383_i64], [%c1_i64, %c1_i64, %c2_i64, %c256_i64], [%c0_i64, %c0_i64, %c4194304_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    airrt.wait_all %0
    return
  }
}

// -----

// The pieces are awaited where the transfer was, not straight after the
// pieces: a design that waits late keeps the overlap it asked for.
//
// Here an unrelated channel's transfer sits between the folded one and the
// wait_all that covers both. The pieces' awaits must land after that channel's
// config, not before it.

// CHECK-LABEL: aie.device(npu1)
// CHECK: aiex.dma_configure_task_for @airMemcpyId4
// CHECK: aiex.dma_configure_task_for @airMemcpyId4
// CHECK: aiex.dma_configure_task_for @airMemcpyId5
// CHECK: aiex.dma_await_task
// CHECK: aiex.dma_await_task
// CHECK: aiex.dma_await_task

module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    %shim_noc_tile_1_0 = aie.tile(1, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @airMemcpyId5(%shim_noc_tile_1_0, S2MM, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<268435456xbf16>, %arg1: memref<268435456xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c256_i64 = arith.constant 256 : i64
    %c16383_i64 = arith.constant 16383 : i64
    %c4194304_i64 = arith.constant 4194304 : i64
    %c4_i32 = arith.constant 4 : i32
    %c5_i32 = arith.constant 5 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c16383_i64], [%c1_i64, %c1_i64, %c2_i64, %c256_i64], [%c0_i64, %c0_i64, %c4194304_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    %1 = airrt.dma_memcpy_nd(%c5_i32, %c0_i64, %c0_i64, %arg1[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c256_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @airMemcpyId5} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    airrt.wait_all %0, %1
    return
  }
}

// -----

// A dim outside the folded one that still walks blocks the fold. The pieces are
// issued back to back, so that dim ends up traversed inside each piece instead
// of around them -- (d,k) order becomes (k,d). Same addresses, different arrival
// order, which an S2MM consumer synchronising on locks reads as corrupt data.
// Here dim 0 is a stride-0 repeat of wrap 2: it revisits the same addresses, so
// order is the only thing that distinguishes it. Shape taken from the
// llama-3.2-1B int4 bfp16 prefill, which this silently miscompiled.

// CHECK-LABEL: aie.device(npu1)
// CHECK: aie.dma_bd(%arg0 : memref<268435456xbf16> offset = 0 len = 589824 sizes = [2, 384, 768] strides = [1179648, 768, 1])

module {
  aie.device(npu1) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, S2MM, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<268435456xbf16>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c384_i64 = arith.constant 384 : i64
    %c768_i64 = arith.constant 768 : i64
    %c1179648_i64 = arith.constant 1179648 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c2_i64, %c2_i64, %c384_i64, %c768_i64], [%c0_i64, %c1179648_i64, %c768_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<268435456xbf16>) : !airrt.event
    airrt.wait_all %0
    return
  }
}

// -----

// The field counts 32-bit words, not elements: an i8 stride of 1179648
// elements is 294912 words and fits, so the eight row blocks stay one BD.
// (Split, they were eight tasks on one channel, where the other channels'
// matching work is one task each.)

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.dma_bd(%arg0 : memref<32x64x4608xi8> offset = 0 len = 1179648 sizes = [8, 192, 768] strides = [1179648, 768, 1])
// CHECK-NOT: aie.dma_bd

module {
  aie.device(npu2) {
    %shim_noc_tile_0_0 = aie.tile(0, 0)
    aie.shim_dma_allocation @airMemcpyId4(%shim_noc_tile_0_0, MM2S, 0)
  } {sym_name = "forward_0"}
  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "forward_0"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 0 : i64, sym_name = "herd_0"}
    }
  }
  func.func @forward(%arg0: memref<32x64x4608xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8_i64 = arith.constant 8 : i64
    %c192_i64 = arith.constant 192 : i64
    %c768_i64 = arith.constant 768 : i64
    %c1179648_i64 = arith.constant 1179648 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "forward_0" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c8_i64, %c192_i64, %c768_i64], [%c0_i64, %c1179648_i64, %c768_i64, %c1_i64]) {metadata = @airMemcpyId4} : (i32, i64, i64, memref<32x64x4608xi8>) : !airrt.event
    return
  }
}
