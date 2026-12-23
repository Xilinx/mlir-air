//===- shim_inputs_kept.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-ctrl-pkt-shim-sharing='multicast-span=0' | FileCheck %s

// Shim inputs that stay as they are, beside ones that are rewritten, and the
// overlay's sharing lists across devices.

// @mixed: the packet flow out of shim MM2S 0 merges into memtile S2MM 0 with a
// packet flow from a core, which no route replaces, so it stays a packet flow
// and the receiving program keeps its channel index. The circuit out of shim
// MM2S 1 has a receiver of its own and becomes a route.
// CHECK-LABEL: aie.device(npu2) @mixed
// CHECK: aie.shim_dma_allocation @kept(%{{.*}}, MM2S, 0)
// CHECK: aie.route_endpoint @moved(%{{.*}}) DMA {channelIndex = 1 : i32, fifoName = "moved"}
// CHECK: aie.route_endpoint @air_shim_rx_0_1_1(%{{.*}}) DMA {channelIndex = 1 : i32}
// CHECK: aie.route from @moved to [@air_shim_rx_0_1_1]
// CHECK: aie.packet_flow(2) {
// CHECK-NEXT: aie.packet_source<%{{.*}}, DMA : 0>
// CHECK: aie.packet_flow(5) {
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.dma_start(S2MM, @air_shim_rx_0_1_1,

// @header: a packet flow that keeps its header at the receiver, a circuit into
// a tile whose DMA program has no S2MM start on the channel, a broadcast with
// a branch into a core's stream port, and an input a core issues by channel
// and BD id (air.device_issue_*) stay.
// CHECK-LABEL: aie.device(npu2) @header
// CHECK-NOT: aie.route
// CHECK: aie.shim_dma_allocation @hdr(%{{.*}}, MM2S, 0)
// CHECK: aie.shim_dma_allocation @nostart(%{{.*}}, MM2S, 0)
// CHECK: aie.shim_dma_allocation @bcast(%{{.*}}, MM2S, 0)
// CHECK: aie.shim_dma_allocation @issued(%{{.*}}, MM2S, 0)
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 1)
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 0)
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, Core : 0)
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}, DMA : 0)
// CHECK: aie.packet_flow(4) {

// @other: a second device with an input on column 0. Each overlay channel lists
// every device's inputs of its column.
// CHECK-LABEL: aie.device(npu2) @other
// CHECK: aie.route_endpoint @second(%{{.*}}) DMA {channelIndex = 0 : i32, fifoName = "second"}

// CHECK-LABEL: aie.device(npu2) @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan{{[0-9]}}(%{{.*}}, MM2S, {{[0-9]}}) {{{.*}}aie.shareable_with = [@moved, @second]

module {
  aie.device(npu2) @mixed {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    %b0 = aie.buffer(%mt) : memref<64xi32>
    %b1 = aie.buffer(%mt) : memref<64xi32>
    %l0 = aie.lock(%mt, 0) {init = 1 : i32}
    %l1 = aie.lock(%mt, 1) {init = 1 : i32}
    aie.shim_dma_allocation @kept(%shim, MM2S, 0)
    aie.shim_dma_allocation @moved(%shim, MM2S, 1)
    aie.flow(%shim, DMA : 1, %mt, DMA : 1)
    aie.packet_flow(2) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%mt, DMA : 0>
    }
    aie.packet_flow(5) {
      aie.packet_source<%core, DMA : 0>
      aie.packet_dest<%mt, DMA : 0>
    }
    %m = aie.memtile_dma(%mt) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b0 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l0, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      %1 = aie.dma_start(S2MM, 1, ^bb3, ^bb4)
    ^bb3:
      aie.use_lock(%l1, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b1 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l1, Release, %c1)
      aie.next_bd ^bb3
    ^bb4:
      aie.end
    }
    aie.runtime_sequence @mseq(%a: memref<64xi32>, %b: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 2>}
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @moved {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%1)
      aiex.dma_free_task(%0)
      aiex.dma_free_task(%1)
    }
  }
  aie.device(npu2) @header {
    %shim1 = aie.tile(1, 0)
    %mt1 = aie.tile(1, 1)
    %shim2 = aie.tile(2, 0)
    %mt2 = aie.tile(2, 1)
    %b0 = aie.buffer(%mt1) : memref<64xi32>
    %l0 = aie.lock(%mt1, 0) {init = 1 : i32}
    %shim3 = aie.tile(3, 0)
    %core3 = aie.tile(3, 2)
    %shim4 = aie.tile(4, 0)
    %core4 = aie.tile(4, 2)
    %b3 = aie.buffer(%core3) : memref<64xi32>
    %l3 = aie.lock(%core3, 0) {init = 1 : i32}
    %b4 = aie.buffer(%core4) : memref<64xi32>
    %l4 = aie.lock(%core4, 0) {init = 1 : i32}
    aie.shim_dma_allocation @hdr(%shim1, MM2S, 0)
    aie.shim_dma_allocation @nostart(%shim2, MM2S, 0)
    aie.shim_dma_allocation @bcast(%shim3, MM2S, 0)
    aie.shim_dma_allocation @issued(%shim4, MM2S, 0)
    aie.flow(%shim2, DMA : 0, %mt2, DMA : 1)
    aie.flow(%shim3, DMA : 0, %core3, DMA : 0)
    aie.flow(%shim3, DMA : 0, %core3, Core : 0)
    aie.flow(%shim4, DMA : 0, %core4, DMA : 0)
    %m3 = aie.mem(%core3) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l3, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b3 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l3, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    %m4 = aie.mem(%core4) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l4, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b4 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l4, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.packet_flow(4) {
      aie.packet_source<%shim1, DMA : 0>
      aie.packet_dest<%mt1, DMA : 0>
    } {keep_pkt_header = true}
    %m = aie.memtile_dma(%mt1) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b0 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l0, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.runtime_sequence @hseq(%a: memref<64xi32>, %d: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @hdr {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 4>}
        aie.end
      }
      aiex.dma_start_task(%0)
      aiex.dma_free_task(%0)
      %1 = aiex.dma_configure_task_for @issued {
        aie.dma_bd(%d : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {air.device_issue_count = 1 : i64}
      aiex.dma_start_task(%1)
      aiex.dma_free_task(%1)
    }
  }
  aie.device(npu2) @other {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %b0 = aie.buffer(%core) : memref<64xi32>
    %l0 = aie.lock(%core, 0) {init = 1 : i32}
    aie.shim_dma_allocation @second(%shim, MM2S, 0)
    aie.flow(%shim, DMA : 0, %core, DMA : 0)
    %m = aie.mem(%core) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l0, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b0 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l0, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.runtime_sequence @oseq(%a: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @second {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%0)
      aiex.dma_free_task(%0)
    }
  }
}
