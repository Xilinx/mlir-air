//===- memtile_packet_ring_per_loop_npu3.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" | FileCheck %s --check-prefix=NPU2
// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s --check-prefix=NPU3

// Two packet puts from one memtile buffer, one in a loop and one after it.
// On npu2 they share a memtile MM2S channel. On npu3 a packet MM2S channel
// replays its BDs in a fixed cycle, so puts from different loops get their own
// channels.

// NPU2: aie.packet_flow(0)
// NPU2:   aie.packet_source<%{{.*}}, DMA : 0>
// NPU2: aie.packet_flow(1)
// NPU2:   aie.packet_source<%{{.*}}, DMA : 0>
// NPU2: aie.memtile_dma
// NPU2:   aie.dma_start(MM2S, 0,
// NPU2:   aie.dma_start(MM2S, 0,

// NPU3: aie.packet_flow(0)
// NPU3:   aie.packet_source<%{{.*}}, DMA : 0>
// NPU3: aie.packet_flow(1)
// NPU3:   aie.packet_source<%{{.*}}, DMA : 1>
// NPU3: aie.memtile_dma
// NPU3:   aie.dma_start(MM2S, 0,
// NPU3:   aie.dma_start(MM2S, 1,

air.channel @p0 [1, 1] {channel_type = "npu_dma_packet"}
air.channel @p1 [1, 1] {channel_type = "npu_dma_packet"}
func.func @ring_loops() {
  %c1 = arith.constant 1 : index
  air.launch (%a, %b) in (%c=%c1, %d=%c1) {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %t, %l2 = air.execute -> (memref<16xbf16, 1>) {
        %alloc = memref.alloc() : memref<16xbf16, 1>
        air.execute_terminator %alloc : memref<16xbf16, 1>
      }
      scf.for %i = %c0 to %c2 step %c1_0 {
        air.channel.put @p0[] (%l2[] [] []) : (memref<16xbf16, 1>)
      }
      air.channel.put @p1[] (%l2[] [] []) : (memref<16xbf16, 1>)
      %d_ = air.execute {memref.dealloc %l2 : memref<16xbf16, 1>}
      air.herd @h0 tile (%tx0, %ty0) in (%sx0=%c1_0, %sy0=%c1_0) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %tok0, %l1a = air.execute -> (memref<16xbf16, 2>) {
          %aa = memref.alloc() : memref<16xbf16, 2>
          air.execute_terminator %aa : memref<16xbf16, 2>
        }
        scf.for %j = %c0_h to %c2_h step %c1_h {
          air.channel.get @p0[] (%l1a[] [] []) : (memref<16xbf16, 2>)
        }
        %d0 = air.execute {memref.dealloc %l1a : memref<16xbf16, 2>}
      }
      air.herd @h1 tile (%tx1, %ty1) in (%sx1=%c1_0, %sy1=%c1_0) {
        %tok1, %l1b = air.execute -> (memref<16xbf16, 2>) {
          %bb = memref.alloc() : memref<16xbf16, 2>
          air.execute_terminator %bb : memref<16xbf16, 2>
        }
        air.channel.get @p1[] (%l1b[] [] []) : (memref<16xbf16, 2>)
        %d1 = air.execute {memref.dealloc %l1b : memref<16xbf16, 2>}
      }
    }
  }
  return
}
