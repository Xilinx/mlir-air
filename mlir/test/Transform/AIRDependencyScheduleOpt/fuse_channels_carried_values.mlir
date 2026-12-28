//===- fuse_channels_carried_values.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-fuse-channels="aggressive-mode=L1" | FileCheck %s

// Two host loops feeding one core loop, each carrying the offset it reads
// at, stepped by its own amount (A's columns by 32, B's rows by 2048). The
// channels are not multiplexed into one loop, whose clone of B's transfer
// would read A's offset: each loop keeps its offset and its step.

// CHECK-LABEL: func.func @two_offsets
// CHECK: scf.for {{.*}} iter_args(%[[A:[^ ]*]] = %c0
// CHECK: air.channel.put {{.*}}(%{{.*}}[%c0, %[[A]]]
// CHECK: arith.addi %[[A]], %c32
// CHECK: scf.for {{.*}} iter_args(%[[B:[^ ]*]] = %c0
// CHECK: air.channel.put {{.*}}(%{{.*}}[%c0, %[[B]]]
// CHECK: arith.addi %[[B]], %c2048
// CHECK: air.segment

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  func.func @two_offsets(%a: memref<*xbf16>, %b: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%sx=%c1, %sy=%c1) args(%A=%a, %B=%b) : memref<*xbf16>, memref<*xbf16> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c2048 = arith.constant 2048 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %1 = air.wait_all async
      %2:2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%o = %c0, %t = %1) -> (index, !air.async.token) : i32 {
        %p = air.channel.put async [%t] @channel_0[%c0, %c0] (%A[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
        %n = arith.addi %o, %c32 : index
        scf.yield %n, %p : index, !air.async.token
      }
      %3 = air.wait_all async
      %4:2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%o = %c0, %t = %3) -> (index, !air.async.token) : i32 {
        %p = air.channel.put async [%t] @channel_1[%c0, %c0] (%B[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
        %n = arith.addi %o, %c2048 : index
        scf.yield %n, %p : index, !air.async.token
      }
      %5 = air.segment @seg async {
        %c1_1 = arith.constant 1 : index
        %6 = air.herd @herd async tile (%x, %y) in (%hx=%c1_1, %hy=%c1_1) {
          %c0_i32_2 = arith.constant 0 : i32
          %c1_i32_2 = arith.constant 1 : i32
          %c2_i32_2 = arith.constant 2 : i32
          %ta, %bufa = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %tb, %bufb = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %w = air.wait_all async [%ta, %tb]
          %l0 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %w) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_0[%x, %y] (%bufa[] [] []) {id = 3 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_1[%x, %y] (%bufb[] [] []) {id = 4 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufb : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The same, the offsets stepped by one multiply's low and high results: not
// alike either.

// CHECK-LABEL: func.func @two_results
// CHECK: air.channel.put {{.*}}@channel_0
// CHECK: arith.mului_extended
// CHECK: scf.yield %low
// CHECK: air.channel.put {{.*}}@channel_1
// CHECK: arith.mului_extended
// CHECK: scf.yield %high
module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  func.func @two_results(%a: memref<*xbf16>, %b: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%sx=%c1, %sy=%c1) args(%A=%a, %B=%b) : memref<*xbf16>, memref<*xbf16> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c2048 = arith.constant 2048 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %1 = air.wait_all async
      %c3_i32 = arith.constant 3 : i32
      %2:2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%o = %c3_i32, %t = %1) -> (i32, !air.async.token) : i32 {
        %oi = arith.index_cast %o : i32 to index
        %p = air.channel.put async [%t] @channel_0[%c0, %c0] (%A[%c0, %oi] [%c32, %c32] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
        %lo, %hi = arith.mului_extended %o, %c2_i32 : i32
        scf.yield %lo, %p : i32, !air.async.token
      }
      %3 = air.wait_all async
      %4:2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%o = %c3_i32, %t = %3) -> (i32, !air.async.token) : i32 {
        %oi = arith.index_cast %o : i32 to index
        %p = air.channel.put async [%t] @channel_1[%c0, %c0] (%B[%c0, %oi] [%c32, %c32] [%c64, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
        %lo, %hi = arith.mului_extended %o, %c2_i32 : i32
        scf.yield %hi, %p : i32, !air.async.token
      }
      %5 = air.segment @seg async {
        %c1_1 = arith.constant 1 : index
        %6 = air.herd @herd async tile (%x, %y) in (%hx=%c1_1, %hy=%c1_1) {
          %c0_i32_2 = arith.constant 0 : i32
          %c1_i32_2 = arith.constant 1 : i32
          %c2_i32_2 = arith.constant 2 : i32
          %ta, %bufa = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %tb, %bufb = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %w = air.wait_all async [%ta, %tb]
          %l0 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %w) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_0[%x, %y] (%bufa[] [] []) {id = 3 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_1[%x, %y] (%bufb[] [] []) {id = 4 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufb : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
        }
      }
    }
    return
  }
}
