//===- packet_l3_put_user_dominance.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// air-to-aie reorders L3 (DDR) packet puts into flow order one put at a time,
// leaving a put in place when it waits on a side-effecting op. Here the second
// @pkt_in_0 put waits on a get, so it stays where it is, and moving the first
// @pkt_in_1 put after it would leave the second @pkt_in_1 put, which waits on
// the first, ahead of its operand ("operand #0 does not dominate this use").
// A put may not be moved past a user of its token.

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu1_1col' | FileCheck %s

// CHECK-LABEL: func.func @func_l3_put_user
// CHECK: %[[A0:.*]] = air.channel.put async @pkt_in_0
// CHECK: %[[B0:.*]] = air.channel.put async @pkt_in_1
// CHECK: air.channel.put async [%[[B0]]] @pkt_in_1
// CHECK: %[[G:.*]] = air.channel.get async @out
// CHECK: air.channel.put async [%[[A0]], %[[G]]] @pkt_in_0

module {
  air.channel @pkt_in_0 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @pkt_in_1 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out [1, 1]
  func.func @func_l3_put_user(%arg0: memref<128xi32>, %arg1: memref<128xi32>, %arg2: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a0 = air.channel.put async @pkt_in_0[] (%arg0[%c0] [%c64] [%c1]) {id = 1 : i32} : (memref<128xi32>)
    %b0 = air.channel.put async @pkt_in_1[] (%arg1[%c0] [%c64] [%c1]) {id = 2 : i32} : (memref<128xi32>)
    %b1 = air.channel.put async [%b0] @pkt_in_1[] (%arg1[%c64] [%c64] [%c1]) {id = 3 : i32} : (memref<128xi32>)
    %g = air.channel.get async @out[] (%arg2[] [] []) {id = 4 : i32} : (memref<64xi32>)
    %a1 = air.channel.put async [%a0, %g] @pkt_in_0[] (%arg0[%c64] [%c64] [%c1]) {id = 5 : i32} : (memref<128xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      %l2_1 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 6 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 7 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 8 : i32} : (memref<64xi32, 1>)
      air.channel.put @to_core[] (%l2_0[] [] []) {id = 9 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        %res = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%buf[] [] []) {id = 10 : i32} : (memref<64xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%res[] [] []) {id = 11 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
        memref.dealloc %res : memref<64xi32, 2>
      }
      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) {id = 12 : i32} : (memref<64xi32, 1>)
      air.channel.put @out[] (%l2_out[] [] []) {id = 13 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 14 : i32} : (memref<64xi32, 1>)
      memref.dealloc %l2_0 : memref<64xi32, 1>
      memref.dealloc %l2_1 : memref<64xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    return
  }
}
