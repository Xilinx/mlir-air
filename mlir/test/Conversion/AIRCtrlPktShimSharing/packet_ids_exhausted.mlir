//===- packet_ids_exhausted.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-ctrl-pkt-shim-sharing -verify-diagnostics

// Every packet id a route may take is held by another flow: the circuit out of
// the shim cannot become a route, and the pass fails rather than drop it.

module {
  aie.device(npu2) @full {
    %shim = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    %a = aie.tile(1, 2)
    %b = aie.tile(1, 3)
    %buf = aie.buffer(%t) : memref<64xi32>
    %l = aie.lock(%t, 0) {init = 1 : i32}
    // expected-error @+1 {{no packet id left to route this shim input}}
    aie.shim_dma_allocation @in0(%shim, MM2S, 0)
    aie.flow(%shim, DMA : 0, %t, DMA : 0)
    aie.packet_flow(0) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(1) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(2) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(3) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(4) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(5) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(6) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(7) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(8) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(9) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(10) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(11) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(12) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(13) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(14) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(16) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(17) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(18) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(19) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(20) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(21) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(22) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(23) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(24) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(25) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    aie.packet_flow(28) {
      aie.packet_source<%a, DMA : 0>
      aie.packet_dest<%b, DMA : 1>
    }
    %m = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l, AcquireGreaterEqual, %c1)
      aie.dma_bd(%buf : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.runtime_sequence @seq(%x: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%x : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%0)
      aiex.dma_free_task(%0)
    }
  }
}
