//===- shim_pkt_spread_ordered_receiver_npu3.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// On AIE4, packet flows that one shim channel sends to the same compute-tile
// S2MM channel stay on that shim channel. The receiving BD ring is in-order, so
// it depends on the shim sending them one after another; spread over the
// shim's other MM2S channels they would run in parallel and land in each
// other's buffers.

// RUN: air-opt %s --split-input-file -air-to-aie='row-offset=2 col-offset=0 device=npu3' | FileCheck %s

// Three inputs into one core share its S2MM ring: one shim MM2S channel.
// CHECK-LABEL: aie.device(npu3) @seg_one_core
// CHECK-DAG: aie.shim_dma_allocation @air_in_0({{.*}}, MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_in_1({{.*}}, MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_in_2({{.*}}, MM2S, 0)

module {
  air.channel @in_0 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @in_1 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @in_2 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @out [1, 1]
  func.func @one_core(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>, %o: memref<64xi32>) {
    air.channel.put @in_0[] (%a[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.channel.put @in_1[] (%b[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.channel.put @in_2[] (%c[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.segment @seg_one_core {
      %c1 = arith.constant 1 : index
      air.herd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {sym_name = "herd0"} {
        %ba = memref.alloc() : memref<64xi32, 2>
        %bb = memref.alloc() : memref<64xi32, 2>
        %bc = memref.alloc() : memref<64xi32, 2>
        air.channel.get @in_0[] (%ba[] [] []) {id = 4 : i32} : (memref<64xi32, 2>)
        air.channel.get @in_1[] (%bb[] [] []) {id = 5 : i32} : (memref<64xi32, 2>)
        air.channel.get @in_2[] (%bc[] [] []) {id = 6 : i32} : (memref<64xi32, 2>)
        air.channel.put @out[] (%bc[] [] []) {id = 7 : i32} : (memref<64xi32, 2>)
        memref.dealloc %ba : memref<64xi32, 2>
        memref.dealloc %bb : memref<64xi32, 2>
        memref.dealloc %bc : memref<64xi32, 2>
      }
    }
    air.channel.get @out[] (%o[] [] []) {id = 8 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// Two inputs into two different cores have separate rings, so the spread still
// gives each its own shim MM2S channel.
// CHECK-LABEL: aie.device(npu3) @seg_two_cores
// CHECK-DAG: aie.shim_dma_allocation @air_in_a({{.*}}, MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_in_b({{.*}}, MM2S, 1)

module {
  air.channel @in_a [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @in_b [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @out_a [1, 1]
  air.channel @out_b [1, 1]
  func.func @two_cores(%a: memref<64xi32>, %b: memref<64xi32>, %oa: memref<64xi32>, %ob: memref<64xi32>) {
    air.channel.put @in_a[] (%a[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.channel.put @in_b[] (%b[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.segment @seg_two_cores {
      %c1 = arith.constant 1 : index
      air.herd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {sym_name = "herd_a", x_loc = 0 : i64, y_loc = 2 : i64} {
        %ba = memref.alloc() : memref<64xi32, 2>
        air.channel.get @in_a[] (%ba[] [] []) {id = 3 : i32} : (memref<64xi32, 2>)
        air.channel.put @out_a[] (%ba[] [] []) {id = 4 : i32} : (memref<64xi32, 2>)
        memref.dealloc %ba : memref<64xi32, 2>
      }
      air.herd tile(%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {sym_name = "herd_b", x_loc = 0 : i64, y_loc = 3 : i64} {
        %bb = memref.alloc() : memref<64xi32, 2>
        air.channel.get @in_b[] (%bb[] [] []) {id = 5 : i32} : (memref<64xi32, 2>)
        air.channel.put @out_b[] (%bb[] [] []) {id = 6 : i32} : (memref<64xi32, 2>)
        memref.dealloc %bb : memref<64xi32, 2>
      }
    }
    air.channel.get @out_a[] (%oa[] [] []) {id = 7 : i32} : (memref<64xi32>)
    air.channel.get @out_b[] (%ob[] [] []) {id = 8 : i32} : (memref<64xi32>)
    return
  }
}
