//===- runtime_length_rows_unfit.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" %s | FileCheck %s

// A runtime length under a BD iteration is counted in rows that fit the buffer
// twice past the iteration's span. Here none does (n * 64 elements of a
// 128-element buffer, iterating twice by 64), so the BD keeps its runtime
// length rather than losing it: no length parameter is declared.

// CHECK-NOT: aiex.scratchpad_parameter
// CHECK: aie.dma_bd(%{{.*}} : memref<128xi32> offset = 0 len = %{{.*}}) {iteration = #aie.bd_iteration<size = 2, stride = 64, current = 0>}
// CHECK-NOT: length_parameter
module {
  aie.device(npu2) @d {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @in(%t, MM2S, 0)
    aie.runtime_sequence @s(%buf: memref<128xi32>, %n: i32) {
      %c64 = arith.constant 64 : i32
      %len = arith.muli %n, %c64 : i32
      %task = aiex.dma_configure_task_for @in {
        aie.dma_bd(%buf : memref<128xi32> offset = 0 len = %len) {iteration = #aie.bd_iteration<size = 2, stride = 64, current = 0>}
        aie.end
      }
      aiex.dma_start_task(%task)
      aiex.dma_await_task(%task)
    }
  }
}
