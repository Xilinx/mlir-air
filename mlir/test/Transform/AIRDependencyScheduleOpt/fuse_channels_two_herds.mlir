//===- fuse_channels_two_herds.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" | FileCheck %s

// Two channels sent one after the other, each read in a loop by a core of
// its own herd: the loops are not one core's loops one after the other, so
// the channels are not concatenated -- they stay two routes.

// CHECK-LABEL: func.func @two_herds
// CHECK: air.channel.put{{.*}}@c0[
// CHECK: air.channel.put{{.*}}@c1[
// CHECK: air.herd @h0
// CHECK: air.channel.get{{.*}}@c0[
// CHECK: air.herd @h1
// CHECK: air.channel.get{{.*}}@c1[

module {
  air.channel @c0 [1, 1]
  air.channel @c1 [1, 1]
  func.func @two_herds(%arg0: memref<4096xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0_, %l1_) in (%l2_=%c1, %l3_=%c1) args(%a4=%arg0) : memref<4096xf32> {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c256 = arith.constant 256 : index
      %c4096 = arith.constant 4096 : index
      %t0 = air.wait_all async
      %l0 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %t0) -> (!air.async.token) {
        %p = air.channel.put async [%t] @c0[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 1 : i32} : (memref<4096xf32>)
        scf.yield %p : !air.async.token
      }
      %l1 = scf.for %i = %c0 to %c4096 step %c256 iter_args(%t = %l0) -> (!air.async.token) {
        %p = air.channel.put async [%t] @c1[%c0, %c0] (%a4[%i] [%c256] [%c1_l]) {id = 2 : i32} : (memref<4096xf32>)
        scf.yield %p : !air.async.token
      }
      %4 = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %5 = air.herd @h0 async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c4096_h = arith.constant 4096 : index
          %tb, %buf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %r0 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @c0[%x, %y] (%buf[] [] []) {id = 11 : i32} : (memref<256xf32, 2>)
            %e = air.execute [%g] {
              %cst = arith.constant 1.0 : f32
              memref.store %cst, %buf[%c0_h] : memref<256xf32, 2>
            }
            scf.yield %e : !air.async.token
          }
        }
        %6 = air.herd @h1 async [%5] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c4096_h = arith.constant 4096 : index
          %tb, %buf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %r1 = scf.for %i = %c0_h to %c4096_h step %c256_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @c1[%x, %y] (%buf[] [] []) {id = 12 : i32} : (memref<256xf32, 2>)
            %e = air.execute [%g] {
              %cst = arith.constant 1.0 : f32
              memref.store %cst, %buf[%c0_h] : memref<256xf32, 2>
            }
            scf.yield %e : !air.async.token
          }
        }
      }
    }
    return
  }
}
