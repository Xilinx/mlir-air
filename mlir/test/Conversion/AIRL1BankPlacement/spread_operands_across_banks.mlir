//===- spread_operands_across_banks.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-l1-bank-placement | FileCheck %s

// The core of (0, 2) passes %a and %b together to a kernel marked
// air.spread_operands_across_banks. Packed after the 2 KB stack, %b would
// straddle into %a's 16 KB bank; it moves up to the next bank, and the buffer
// no marked call passes follows it. The core of (1, 2) calls an unmarked
// kernel and keeps the allocator's placement.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 2048 : i32, sym_name = "a"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 16384 : i32, sym_name = "b"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 25600 : i32, sym_name = "cold"}
// CHECK: aie.buffer(%{{.*}}tile_1_2) {sym_name = "d"}
// CHECK: aie.buffer(%{{.*}}tile_1_2) {sym_name = "e"}

module {
  aie.device(npu2) {
    %t02 = aie.tile(0, 2)
    %t12 = aie.tile(1, 2)
    %a = aie.buffer(%t02) {sym_name = "a"} : memref<9216xi8>
    %b = aie.buffer(%t02) {sym_name = "b"} : memref<9216xi8>
    %cold = aie.buffer(%t02) {sym_name = "cold"} : memref<1024xi8>
    %d = aie.buffer(%t12) {sym_name = "d"} : memref<9216xi8>
    %e = aie.buffer(%t12) {sym_name = "e"} : memref<9216xi8>
    func.func private @together(memref<9216xi8>, memref<9216xi8>) attributes {air.spread_operands_across_banks}
    func.func private @plain(memref<9216xi8>, memref<9216xi8>)
    %c02 = aie.core(%t02) {
      func.call @together(%a, %b) : (memref<9216xi8>, memref<9216xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
    %c12 = aie.core(%t12) {
      func.call @plain(%d, %e) : (memref<9216xi8>, memref<9216xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
  }
}
