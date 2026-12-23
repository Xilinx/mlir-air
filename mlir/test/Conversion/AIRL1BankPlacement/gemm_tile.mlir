//===- gemm_tile.mlir ------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-l1-bank-placement | FileCheck %s

// The L1 of a 64 x 128 bfp16 GEMM core: double-buffered A strips (4608 B) and
// B tiles (9216 B) and a 32 KB f32 C tile, a 2 KB stack. C fills two of the
// four 16 KB banks, so A and B share the other two with the stack, and an
// A / B pair of one call lands in different banks only if the pairs are split
// across both: A0 and B1 below C, B0 and A1 above it. The operands reach the
// calls through views.

// CHECK-LABEL: aie.device(npu2) @gemm
// CHECK-DAG: %[[A0:.*]] = aie.buffer(%{{.*}}tile_0_2) {address = 2048 : i32, sym_name = "a0"}
// CHECK-DAG: %[[A1:.*]] = aie.buffer(%{{.*}}tile_0_2) {address = 58368 : i32, sym_name = "a1"}
// CHECK-DAG: %[[B0:.*]] = aie.buffer(%{{.*}}tile_0_2) {address = 49152 : i32, sym_name = "b0"}
// CHECK-DAG: %[[B1:.*]] = aie.buffer(%{{.*}}tile_0_2) {address = 6656 : i32, sym_name = "b1"}
// CHECK-DAG: %[[C:.*]] = aie.buffer(%{{.*}}tile_0_2) {address = 16384 : i32, sym_name = "c"}

// Left alone: a buffer already placed, a core with no stack size, a call
// passing one buffer, and a tile with more buffers passed together than the
// search takes.
// CHECK-LABEL: aie.device(npu2) @kept
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 32768 : i32, sym_name = "pinned"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {sym_name = "free"}
// CHECK: aie.buffer(%{{.*}}tile_1_2) {sym_name = "nostack0"}
// CHECK: aie.buffer(%{{.*}}tile_1_2) {sym_name = "nostack1"}
// CHECK: aie.buffer(%{{.*}}tile_2_2) {sym_name = "single"}
// CHECK-NOT: address
// CHECK: aie.core

module {
  aie.device(npu2) @gemm {
    %t = aie.tile(0, 2)
    %a0 = aie.buffer(%t) {sym_name = "a0"} : memref<4608xi8>
    %a1 = aie.buffer(%t) {sym_name = "a1"} : memref<4608xi8>
    %b0 = aie.buffer(%t) {sym_name = "b0"} : memref<9216xi8>
    %b1 = aie.buffer(%t) {sym_name = "b1"} : memref<9216xi8>
    %c = aie.buffer(%t) {sym_name = "c"} : memref<32768xi8>
    func.func private @mm(memref<4608xi8>, memref<9216xi8>, memref<32768xi8>) attributes {air.spread_operands_across_banks}
    %core = aie.core(%t) {
      %v = memref.reinterpret_cast %c to offset: [0], sizes: [32768], strides: [1] : memref<32768xi8> to memref<32768xi8>
      func.call @mm(%a0, %b0, %v) : (memref<4608xi8>, memref<9216xi8>, memref<32768xi8>) -> ()
      func.call @mm(%a1, %b1, %c) : (memref<4608xi8>, memref<9216xi8>, memref<32768xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
  }
  aie.device(npu2) @kept {
    %t0 = aie.tile(0, 2)
    %t1 = aie.tile(1, 2)
    %t2 = aie.tile(2, 2)
    %t3 = aie.tile(3, 2)
    %pinned = aie.buffer(%t0) {address = 32768 : i32, sym_name = "pinned"} : memref<1024xi8>
    %free = aie.buffer(%t0) {sym_name = "free"} : memref<1024xi8>
    %n0 = aie.buffer(%t1) {sym_name = "nostack0"} : memref<1024xi8>
    %n1 = aie.buffer(%t1) {sym_name = "nostack1"} : memref<1024xi8>
    %s = aie.buffer(%t2) {sym_name = "single"} : memref<1024xi8>
    %m0 = aie.buffer(%t3) {sym_name = "m0"} : memref<1024xi8>
    %m1 = aie.buffer(%t3) {sym_name = "m1"} : memref<1024xi8>
    %m2 = aie.buffer(%t3) {sym_name = "m2"} : memref<1024xi8>
    %m3 = aie.buffer(%t3) {sym_name = "m3"} : memref<1024xi8>
    %m4 = aie.buffer(%t3) {sym_name = "m4"} : memref<1024xi8>
    %m5 = aie.buffer(%t3) {sym_name = "m5"} : memref<1024xi8>
    %m6 = aie.buffer(%t3) {sym_name = "m6"} : memref<1024xi8>
    %m7 = aie.buffer(%t3) {sym_name = "m7"} : memref<1024xi8>
    func.func private @two(memref<1024xi8>, memref<1024xi8>) attributes {air.spread_operands_across_banks}
    func.func private @one(memref<1024xi8>) attributes {air.spread_operands_across_banks}
    func.func private @eight(memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>) attributes {air.spread_operands_across_banks}
    %c0 = aie.core(%t0) {
      func.call @two(%pinned, %free) : (memref<1024xi8>, memref<1024xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
    %c1 = aie.core(%t1) {
      func.call @two(%n0, %n1) : (memref<1024xi8>, memref<1024xi8>) -> ()
      aie.end
    }
    %c2 = aie.core(%t2) {
      func.call @one(%s) : (memref<1024xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
    %c3 = aie.core(%t3) {
      func.call @eight(%m0, %m1, %m2, %m3, %m4, %m5, %m6, %m7) : (memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>, memref<1024xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
  }
}
