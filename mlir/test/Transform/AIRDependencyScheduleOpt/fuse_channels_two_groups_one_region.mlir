//===- fuse_channels_two_groups_one_region.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels | FileCheck %s

// Two pairs of alike channels, (a0, a1) and (b0, b1), whose L3 puts share
// one loop per pair: a1 merges into a0 and b1 into b0, and the region holding
// a0's and b0's puts loops twice -- once per channel of each pair -- not once
// for each merge in it (three trips would send each row three times).

// CHECK-LABEL: func.func @two_groups_one_region
// CHECK-NOT: arith.constant 3 : index
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C2]] step
// CHECK-NEXT: scf.for
// CHECK-NEXT: air.channel.put{{.*}}@a0
// CHECK-NEXT: air.channel.put{{.*}}@b0

module {
  air.channel @a0 [1, 1]
  air.channel @a1 [1, 1]
  air.channel @b0 [1, 1]
  air.channel @b1 [1, 1]
  func.func @two_groups_one_region(%arg0: memref<4096xf32>, %arg1: memref<4096xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0_, %l1_) in (%l2_=%c1, %l3_=%c1) args(%a4=%arg0, %a5=%arg1) : memref<4096xf32>, memref<4096xf32> {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c256 = arith.constant 256 : index
      %c4096 = arith.constant 4096 : index
      %t0 = air.wait_all async
      %l0 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t0) -> (!air.async.token) {
        %p = air.channel.put async [%t] @a0[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 1 : i32} : (memref<4096xf32>)
        %q = air.channel.put async [%t] @b0[%c0, %c0] (%a5[%i] [%c256] [%c1_l]) {id = 2 : i32} : (memref<4096xf32>)
        %w = air.wait_all async [%p, %q]
        scf.yield %w : !air.async.token
      }
      %t1 = air.wait_all async
      %l1 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t1) -> (!air.async.token) {
        %p = air.channel.put async [%t] @a1[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 3 : i32} : (memref<4096xf32>)
        %q = air.channel.put async [%t] @b1[%c0, %c0] (%a5[%i] [%c256] [%c1_l]) {id = 4 : i32} : (memref<4096xf32>)
        %w = air.wait_all async [%p, %q]
        scf.yield %w : !air.async.token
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
          %tc, %bufb = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %r0 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @a0[%x, %y] (%buf[] [] []) {id = 11 : i32} : (memref<256xf32, 2>)
            %h = air.channel.get async [%g] @b0[%x, %y] (%bufb[] [] []) {id = 12 : i32} : (memref<256xf32, 2>)
            scf.yield %h : !air.async.token
          }
          %r1 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %r0) -> (!air.async.token) {
            %g = air.channel.get async [%t] @a1[%x, %y] (%buf[] [] []) {id = 13 : i32} : (memref<256xf32, 2>)
            %h = air.channel.get async [%g] @b1[%x, %y] (%bufb[] [] []) {id = 14 : i32} : (memref<256xf32, 2>)
            scf.yield %h : !air.async.token
          }
        }
      }
    }
    return
  }
}
