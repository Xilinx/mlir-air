//===- header_into_loop_write.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dependency -air-annotate-packet-ids="assign=true" | FileCheck %s

// The payload's last write sits in a loop. The header store joins that write's
// air.execute, not the loop body around it, where it would have no section and
// no token.

// CHECK-LABEL: func.func @loop
// CHECK: scf.for
// CHECK: air.execute
// CHECK: vector.transfer_write
// CHECK-NEXT: vector.store {{.*}} alignment = 4 : memref<64xbf16, 2 : i32>, vector<2xbf16>
// CHECK-NEXT: }
// CHECK: air.channel.put

module {
  air.channel @egress [1, 1] {broadcast_shape = [1 : index, 2 : index], channel_type = "npu_dma_packet", keep_pkt_header}
  func.func @loop(%ph: index, %v: vector<8xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c14 = arith.constant 14 : index
    %c16 = arith.constant 16 : index
    %c34 = arith.constant 34 : index
    %b = memref.alloc() : memref<64xbf16, 2 : i32>
    %d0 = memref.alloc() : memref<17xbf16, 2 : i32>
    %d1 = memref.alloc() : memref<17xbf16, 2 : i32>
    scf.for %i = %c0 to %c8 step %c8 {
      %at = arith.addi %i, %c16 : index
      vector.transfer_write %v, %b[%at] {in_bounds = [true]} : vector<8xbf16>, memref<64xbf16, 2 : i32>
    }
    air.channel.put @egress[%c0, %c0] (%b[%c14] [%c34] [%c1]) dest(%ph) : (memref<64xbf16, 2 : i32>)
    air.channel.get @egress[%c0, %c0] (%d0[] [] []) : (memref<17xbf16, 2 : i32>)
    air.channel.get @egress[%c0, %c1] (%d1[] [] []) : (memref<17xbf16, 2 : i32>)
    return
  }
}

// -----

// A write in a branch may not run, so the store joins the execute that is
// directly in the loop body.

// CHECK-LABEL: func.func @branch_in_loop
// CHECK: scf.for
// CHECK: air.execute
// CHECK-NEXT: vector.transfer_write
// CHECK-NEXT: vector.store {{.*}} alignment = 4 : memref<64xbf16, 2 : i32>, vector<2xbf16>
// CHECK-NEXT: }
// CHECK: scf.if
// CHECK-NOT: vector.store
// CHECK: air.channel.put

module {
  air.channel @egress [1, 1] {broadcast_shape = [1 : index, 2 : index], channel_type = "npu_dma_packet", keep_pkt_header}
  func.func @branch_in_loop(%ph: index, %v: vector<8xbf16>, %p: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c14 = arith.constant 14 : index
    %c16 = arith.constant 16 : index
    %c24 = arith.constant 24 : index
    %c34 = arith.constant 34 : index
    %b = memref.alloc() : memref<64xbf16, 2 : i32>
    %d0 = memref.alloc() : memref<17xbf16, 2 : i32>
    %d1 = memref.alloc() : memref<17xbf16, 2 : i32>
    scf.for %i = %c0 to %c8 step %c8 {
      vector.transfer_write %v, %b[%c16] {in_bounds = [true]} : vector<8xbf16>, memref<64xbf16, 2 : i32>
      scf.if %p {
        vector.transfer_write %v, %b[%c24] {in_bounds = [true]} : vector<8xbf16>, memref<64xbf16, 2 : i32>
      }
    }
    air.channel.put @egress[%c0, %c0] (%b[%c14] [%c34] [%c1]) dest(%ph) : (memref<64xbf16, 2 : i32>)
    air.channel.get @egress[%c0, %c0] (%d0[] [] []) : (memref<17xbf16, 2 : i32>)
    air.channel.get @egress[%c0, %c1] (%d1[] [] []) : (memref<17xbf16, 2 : i32>)
    return
  }
}
