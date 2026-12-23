//===- calls_and_alignment.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-l1-bank-placement | FileCheck %s

// @outlined: the marked call sits in a function the core calls, the form
// air-to-aie gives a loop it outlines, and its operands arrive through a
// memory space cast. The function's arguments lead back to the buffers.
// CHECK-LABEL: aie.device(npu2) @outlined
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 2048 : i32, sym_name = "x"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 16384 : i32, sym_name = "y"}

// @cold: the two buffers of the call go to different banks, and the buffers
// no marked call passes follow them at the vector alignment (64 B), whatever
// their size or element type.
// CHECK-LABEL: aie.device(npu2) @cold
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 2048 : i32, sym_name = "h0"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 16384 : i32, sym_name = "h1"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 17408 : i32, sym_name = "c1"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 17472 : i32, sym_name = "c64"}
// CHECK: aie.buffer(%{{.*}}tile_0_2) {address = 17536 : i32, sym_name = "cidx"}

module {
  aie.device(npu2) @outlined {
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) {sym_name = "x"} : memref<9216xi8, 2 : i32>
    %y = aie.buffer(%t) {sym_name = "y"} : memref<9216xi8, 2 : i32>
    func.func private @mm(memref<9216xi8>, memref<9216xi8>) attributes {air.spread_operands_across_banks}
    func.func private @__air_core_compute_shared_0(%a: memref<9216xi8, 2 : i32>, %b: memref<9216xi8, 2 : i32>) {
      %ca = memref.memory_space_cast %a : memref<9216xi8, 2 : i32> to memref<9216xi8>
      %cb = memref.memory_space_cast %b : memref<9216xi8, 2 : i32> to memref<9216xi8>
      func.call @mm(%ca, %cb) : (memref<9216xi8>, memref<9216xi8>) -> ()
      return
    }
    %core = aie.core(%t) {
      func.call @__air_core_compute_shared_0(%x, %y) : (memref<9216xi8, 2 : i32>, memref<9216xi8, 2 : i32>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
  }
  aie.device(npu2) @cold {
    %t = aie.tile(0, 2)
    %h0 = aie.buffer(%t) {sym_name = "h0"} : memref<1024xi8>
    %h1 = aie.buffer(%t) {sym_name = "h1"} : memref<1024xi8>
    %c1 = aie.buffer(%t) {sym_name = "c1"} : memref<1xi8>
    %c64 = aie.buffer(%t) {sym_name = "c64"} : memref<64xi8>
    %cidx = aie.buffer(%t) {sym_name = "cidx"} : memref<4xindex>
    func.func private @two(memref<1024xi8>, memref<1024xi8>) attributes {air.spread_operands_across_banks}
    %core = aie.core(%t) {
      func.call @two(%h0, %h1) : (memref<1024xi8>, memref<1024xi8>) -> ()
      aie.end
    } {stack_size = 2048 : i32}
  }
}
