//===- shim_inputs_host_chain.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-ctrl-pkt-shim-sharing='multicast-span=1' | FileCheck %s

// A circuit into a host chain's channel (memtile S2MM 0: no aie.dma_start of
// the tile's program names it, the runtime sequence writes its BDs as a task)
// becomes a packet route like one into a channel a DMA program starts: its
// receiving endpoint is pinned to the channel, which the task keeps. Both
// column inputs are routes then, so the overlay may share either channel.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-NOT: aie.flow(%{{.*}}tile_0_0, DMA
// CHECK: aie.route_endpoint @chain_in(%[[SHIM:.*]]) DMA {channelIndex = 0 : i32, fifoName = "chain_in"}
// CHECK: aie.route_endpoint @air_shim_rx_0_1_0(%{{.*}}) DMA {channelIndex = 0 : i32}
// CHECK: aie.route from @chain_in to [@air_shim_rx_0_1_0]
// CHECK: aie.route_endpoint @fixed_in(%[[SHIM]]) DMA {channelIndex = 1 : i32, fifoName = "fixed_in"}
// CHECK: aie.route_endpoint @air_shim_rx_0_1_1(%{{.*}}) DMA {channelIndex = 1 : i32}
// CHECK: aie.route from @fixed_in to [@air_shim_rx_0_1_1]
// CHECK: aie.dma_start(S2MM, @air_shim_rx_0_1_1
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0)

// A packet flow into a host chain's channel on id 31, a tile controller's id,
// taken under the overlay: the route moves to a free id, and so does the host
// chain task's BD that filters on 31.

// CHECK-LABEL: aie.device(npu2) @pkt_chain
// CHECK: aie.route from @p_in to [@air_shim_rx_0_1_0] {packet = #aie.packet_info<pkt_id = [[FREE:[0-9]+]]>}
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0)
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[FREE]]>}
// CHECK: aiex.dma_configure_task_for @p_in
// CHECK: {packet = #aie.packet_info<pkt_id = [[FREE]]>}

// CHECK-LABEL: aie.device(npu2) @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan{{[0-9]}}(%{{.*}}, MM2S, {{[0-9]}}) {{{.*}}aie.shareable_with = [@chain_in, @fixed_in, @p_in]

module {
  aie.device(npu2) @seg {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %b0 = aie.buffer(%mt) : memref<64xi32>
    %b1 = aie.buffer(%mt) : memref<64xi32>
    %l0 = aie.lock(%mt, 0) {init = 1 : i32}
    %l1 = aie.lock(%mt, 1) {init = 1 : i32}
    aie.shim_dma_allocation @chain_in(%shim, MM2S, 0)
    aie.shim_dma_allocation @fixed_in(%shim, MM2S, 1)
    aie.flow(%shim, DMA : 0, %mt, DMA : 0)
    aie.flow(%shim, DMA : 1, %mt, DMA : 1)
    %m = aie.memtile_dma(%mt) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 1, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l1, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b1 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l1, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1 = arith.constant 1 : i32
      %0 = aiex.dma_configure_task(%mt, S2MM, 0) {
        aie.use_lock(%l0, AcquireGreaterEqual, %c1)
        aie.dma_bd(%b0 : memref<64xi32> offset = 0 len = 64)
        aie.use_lock(%l0, Release, %c1)
        aie.end
      } {issue_token = true, repeat_count = 0 : i32}
    }
    aie.runtime_sequence @seq(%a: memref<64xi32>, %b: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @chain_in {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @fixed_in {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%1)
      aiex.dma_await_task(%0)
      aiex.dma_await_task(%1)
    }
  }
  aie.device(npu2) @pkt_chain {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %b0 = aie.buffer(%mt) : memref<64xi32>
    %l0 = aie.lock(%mt, 0) {init = 1 : i32}
    aie.shim_dma_allocation @p_in(%shim, MM2S, 0)
    aie.packet_flow(31) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%mt, DMA : 0>
    }
    aie.runtime_sequence @__air_issue_templates() {
      %c1 = arith.constant 1 : i32
      %0 = aiex.dma_configure_task(%mt, S2MM, 0) {
        aie.use_lock(%l0, AcquireGreaterEqual, %c1)
        aie.dma_bd(%b0 : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 31>}
        aie.use_lock(%l0, Release, %c1)
        aie.end
      } {issue_token = true, repeat_count = 0 : i32}
    }
    aie.runtime_sequence @pseq(%a: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @p_in {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 31>}
        aie.end
      }
      aiex.dma_start_task(%0)
      aiex.dma_await_task(%0)
    }
  }
}
