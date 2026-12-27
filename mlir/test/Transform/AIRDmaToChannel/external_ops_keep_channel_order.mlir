//===- external_ops_keep_channel_order.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel | FileCheck %s

// A segment puts tiles of %a, %b and %a again into one channel, which its herd
// receives in that order. Hoisted to the launch, the puts keep their order on
// the channel: the second put of %a must not move ahead of the put of %b, or
// the herd would receive the tiles of %a where it expects that of %b.

// CHECK-LABEL: func.func @order_on_one_channel
// CHECK: air.launch
// CHECK: air.channel.put {{.*}}@chan_in[] (%{{.*}}[%c0{{.*}}] [%c64{{.*}}]
// CHECK: air.channel.put {{.*}}@chan_in[] (%{{.*}}[%c0{{.*}}] [%c32{{.*}}]
// CHECK: air.channel.put {{.*}}@chan_in[] (%{{.*}}[%c64{{.*}}] [%c64{{.*}}]
// CHECK: air.segment

module {
  air.channel @chan_in []
  func.func @order_on_one_channel(%a: memref<128xbf16>, %b: memref<32xbf16>) {
    %0 = air.launch async () in () args(%la=%a, %lb=%b) : memref<128xbf16>, memref<32xbf16> {
      %1 = air.segment @seg async args(%sa=%la, %sb=%lb) : memref<128xbf16>, memref<32xbf16> {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c32 = arith.constant 32 : index
        %c64 = arith.constant 64 : index
        %p0 = air.channel.put async @chan_in[] (%sa[%c0] [%c64] [%c1]) {id = 1 : i32} : (memref<128xbf16>)
        %p1 = air.channel.put async [%p0] @chan_in[] (%sb[%c0] [%c32] [%c1]) {id = 2 : i32} : (memref<32xbf16>)
        %p2 = air.channel.put async [%p1] @chan_in[] (%sa[%c64] [%c64] [%c1]) {id = 3 : i32} : (memref<128xbf16>)
        %t0, %buf = air.execute -> (memref<160xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<160xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<160xbf16, 1 : i32>
        }
        %g0 = air.channel.get async [%t0] @chan_in[] (%buf[%c0] [%c64] [%c1]) {id = 4 : i32} : (memref<160xbf16, 1 : i32>)
        %g1 = air.channel.get async [%g0] @chan_in[] (%buf[%c64] [%c32] [%c1]) {id = 5 : i32} : (memref<160xbf16, 1 : i32>)
        %c96 = arith.constant 96 : index
        %g2 = air.channel.get async [%g1] @chan_in[] (%buf[%c96] [%c64] [%c1]) {id = 6 : i32} : (memref<160xbf16, 1 : i32>)
        %t1 = air.execute [%g2] {
          memref.dealloc %buf : memref<160xbf16, 1 : i32>
        }
      }
    }
    return
  }
}
