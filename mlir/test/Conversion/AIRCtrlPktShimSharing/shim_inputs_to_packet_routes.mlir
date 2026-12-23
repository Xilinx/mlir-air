//===- shim_inputs_to_packet_routes.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-ctrl-pkt-shim-sharing='multicast-span=2' | FileCheck %s

// Circuits: both shim MM2S channels of column 0 feed the array, which leaves
// the control overlay none of its own. Each circuit out of a shim MM2S channel
// becomes a packet route between named endpoints pinned to the channels the
// circuit used (a broadcast keeps its destinations), the receiving DMA programs name their endpoints, the runtime
// tasks stamp the route's header, and the overlay's channel may be shared with
// the column's inputs. The output channel stays as it is.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-NOT: aie.flow(%{{.*}}tile_0_0, DMA
// CHECK: aie.route_endpoint @in0(%[[SHIM:.*]]) DMA {channelIndex = 0 : i32, fifoName = "in0"}
// CHECK: aie.route_endpoint @air_shim_rx_0_2_0(%{{.*}}) DMA {channelIndex = 0 : i32}
// CHECK: aie.route from @in0 to [@air_shim_rx_0_2_0] {packet = #aie.packet_info<pkt_id = [[ID0:[0-9]+]]>}
// CHECK: aie.route_endpoint @in1(%[[SHIM]]) DMA {channelIndex = 1 : i32, fifoName = "in1"}
// CHECK: aie.route_endpoint @air_shim_rx_0_2_1(%{{.*}}) DMA {channelIndex = 1 : i32}
// CHECK: aie.route_endpoint @air_shim_rx_1_2_0(%{{.*}}) DMA {channelIndex = 0 : i32}
// CHECK: aie.route from @in1 to [@air_shim_rx_0_2_1, @air_shim_rx_1_2_0] {packet = #aie.packet_info<pkt_id = [[ID1:[0-9]+]]>}
// CHECK: aie.shim_dma_allocation @out0(%[[SHIM]], S2MM, 0)
// CHECK: aie.dma_start(S2MM, @air_shim_rx_0_2_0
// CHECK: aie.dma_start(S2MM, @air_shim_rx_0_2_1
// CHECK: aie.dma_start(S2MM, @air_shim_rx_1_2_0
// CHECK: aiex.dma_configure_task_for @in0
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[ID0]]>}
// CHECK: aiex.dma_configure_task_for @in1
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[ID1]]>}
// CHECK: aiex.dma_configure_task_for @out0
// CHECK-NOT: packet
// CHECK: aie.end

// Packet-switched inputs: two allocations share shim MM2S 0, their flows
// (ids 3 and 31) merge into one memtile S2MM channel. Each allocation becomes
// an endpoint on that one channel with a route per id its tasks stamp, the
// receiving channel one endpoint both routes name. 31 is a tile controller's
// id, taken under the overlay: that route, its tasks and the receiving BD that
// filters on it move to a free id.

// CHECK-LABEL: aie.device(npu2) @pkt
// CHECK-NOT: aie.packet_flow
// CHECK: aie.route_endpoint @w(%[[S:.*]]) DMA {channelIndex = 0 : i32, fifoName = "w"}
// CHECK: aie.route_endpoint @air_shim_rx_0_1_0(%{{.*}}) DMA {channelIndex = 0 : i32}
// CHECK: aie.route from @w to [@air_shim_rx_0_1_0] {packet = #aie.packet_info<pkt_id = 3>}
// CHECK: aie.route_endpoint @x(%[[S]]) DMA {channelIndex = 0 : i32, fifoName = "x"}
// CHECK: aie.route from @x to [@air_shim_rx_0_1_0] {packet = #aie.packet_info<pkt_id = [[FREE:[0-9]+]]>}
// CHECK: aie.dma_start(S2MM, @air_shim_rx_0_1_0
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[FREE]]>}
// CHECK: aiex.dma_configure_task_for @w
// CHECK: {packet = #aie.packet_info<pkt_id = 3>}
// CHECK: aiex.dma_configure_task_for @x
// CHECK: {packet = #aie.packet_info<pkt_id = [[FREE]]>}

// CHECK-LABEL: aie.device(npu2) @ctrl_pkt_overlay
// CHECK: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan{{[0-9]}}(%{{.*}}, MM2S, {{[0-9]}}) {{{.*}}aie.shareable_with = [@in0, @in1, @w, @x]

module {
  aie.device(npu2) @seg {
    %shim = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    %t12 = aie.tile(1, 2)
    %b0 = aie.buffer(%t02) : memref<64xi32>
    %b1 = aie.buffer(%t02) : memref<64xi32>
    %b2 = aie.buffer(%t12) : memref<64xi32>
    %l0 = aie.lock(%t02, 0) {init = 1 : i32}
    %l1 = aie.lock(%t02, 1) {init = 1 : i32}
    %l2 = aie.lock(%t12, 0) {init = 1 : i32}
    aie.shim_dma_allocation @in0(%shim, MM2S, 0)
    aie.shim_dma_allocation @in1(%shim, MM2S, 1)
    aie.shim_dma_allocation @out0(%shim, S2MM, 0)
    aie.flow(%shim, DMA : 0, %t02, DMA : 0)
    aie.flow(%shim, DMA : 1, %t02, DMA : 1)
    aie.flow(%shim, DMA : 1, %t12, DMA : 0)
    aie.flow(%t12, DMA : 0, %shim, DMA : 0)
    %m02 = aie.mem(%t02) {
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
    %m12 = aie.mem(%t12) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l2, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b2 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l2, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      %1 = aie.dma_start(MM2S, 0, ^bb3, ^bb4)
    ^bb3:
      aie.use_lock(%l2, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b2 : memref<64xi32> offset = 0 len = 64)
      aie.use_lock(%l2, Release, %c1)
      aie.next_bd ^bb3
    ^bb4:
      aie.end
    }
    aie.runtime_sequence @seq(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%c : memref<64xi32> offset = 0 len = 64)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%2)
      aiex.dma_await_task(%2)
      aiex.dma_free_task(%0)
      aiex.dma_free_task(%1)
    }
  }
  aie.device(npu2) @pkt {
    %shim = aie.tile(0, 0)
    %mt = aie.tile(0, 1)
    %b = aie.buffer(%mt) : memref<64xi32>
    %l = aie.lock(%mt, 0) {init = 1 : i32}
    aie.shim_dma_allocation @w(%shim, MM2S, 0)
    aie.shim_dma_allocation @x(%shim, MM2S, 0)
    aie.packet_flow(3) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%mt, DMA : 0>
    }
    aie.packet_flow(31) {
      aie.packet_source<%shim, DMA : 0>
      aie.packet_dest<%mt, DMA : 0>
    }
    %m = aie.memtile_dma(%mt) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:
      aie.use_lock(%l, AcquireGreaterEqual, %c1)
      aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 31>}
      aie.use_lock(%l, Release, %c1)
      aie.next_bd ^bb1
    ^bb2:
      aie.end
    }
    aie.runtime_sequence @pseq(%a: memref<64xi32>, %c: memref<64xi32>) {
      %0 = aiex.dma_configure_task_for @w {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 3>}
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @x {
        aie.dma_bd(%c : memref<64xi32> offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = 31>}
        aie.end
      }
      aiex.dma_start_task(%1)
      aiex.dma_free_task(%0)
      aiex.dma_free_task(%1)
    }
  }
}
