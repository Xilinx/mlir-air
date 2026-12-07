//===- fuse_channels_three_alike.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels | FileCheck %s

// Three channels carrying the same L3 data the same way, read one after the
// other by a core (three passes over a row): fused into one channel, its L3
// puts in a loop of three trips -- one per merged channel, not two.

// CHECK-LABEL: func.func @three_passes
// CHECK: air.launch
// CHECK: %[[C3:.*]] = arith.constant 3 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C3]] step
// CHECK-NEXT: scf.for
// CHECK: air.channel.put{{.*}}@channel_0
// CHECK-NOT: air.channel.put
// CHECK: air.herd
// CHECK-COUNT-3: air.channel.get{{.*}}@channel_0

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  func.func @three_passes(%arg0: memref<4096xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%a4=%arg0) : memref<4096xf32> {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c256 = arith.constant 256 : index
      %c4096 = arith.constant 4096 : index
      %t0 = air.wait_all async
      %1 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t0) -> (!air.async.token) {
        %p = air.channel.put async [%t] @channel_0[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 1 : i32} : (memref<4096xf32>)
        scf.yield %p : !air.async.token
      }
      %t1 = air.wait_all async
      %2 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t1) -> (!air.async.token) {
        %p = air.channel.put async [%t] @channel_1[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 2 : i32} : (memref<4096xf32>)
        scf.yield %p : !air.async.token
      }
      %t2 = air.wait_all async
      %3 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t2) -> (!air.async.token) {
        %p = air.channel.put async [%t] @channel_2[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 3 : i32} : (memref<4096xf32>)
        scf.yield %p : !air.async.token
      }
      %4 = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %5 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c4096_h = arith.constant 4096 : index
          %tb, %buf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %6 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_0[%x, %y] (%buf[] [] []) {id = 4 : i32} : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %7 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %6) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_1[%x, %y] (%buf[] [] []) {id = 5 : i32} : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %8 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %7) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_2[%x, %y] (%buf[] [] []) {id = 6 : i32} : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %td = air.execute [%8] {
            memref.dealloc %buf : memref<256xf32, 2>
          }
        }
      }
    }
    return
  }
}
