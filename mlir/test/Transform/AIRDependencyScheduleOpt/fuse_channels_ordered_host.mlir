//===- fuse_channels_ordered_host.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-fuse-channels="aggressive-mode=L1" | FileCheck %s

// A core running two loops one after the other, each taking A's and B's
// blocks (channels 0 and 1, then 3 and 4) and then storing its output block
// (channel 2, then 5). The launch issues its host transfers in program order
// (air.preserve_shim_dma_order): the second loop's feeds after the first
// loop's drain, which the core needs before it takes them. Multiplexing the
// channels into one keeps each host transfer where it is, and the two
// outputs, lone transfers of one buffer one after the other, share a channel
// in that order too.

// CHECK-LABEL: func.func @two_loops
// CHECK: air.channel.put {{.*}}@channel_0{{.*}}id = 1
// CHECK: air.channel.put {{.*}}@channel_0{{.*}}id = 2
// CHECK: air.channel.get {{.*}}@channel_2{{.*}}id = 3
// CHECK: air.channel.put {{.*}}@channel_0{{.*}}id = 4
// CHECK: air.channel.put {{.*}}@channel_0{{.*}}id = 5
// CHECK: air.channel.get {{.*}}@channel_2{{.*}}id = 6
// CHECK: air.segment

// Without air.preserve_shim_dma_order the host's order is free, and the
// transfers move: here the outputs' channels are merged with their host
// transfers rebuilt in one place, ahead of the feeds.

// CHECK-LABEL: func.func @two_loops_unordered
// CHECK: air.channel.get {{.*}}id = 3
// CHECK: air.channel.put {{.*}}id = 1
// CHECK: air.channel.put {{.*}}id = 4
// CHECK: air.segment

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  air.channel @channel_3 [1, 1]
  air.channel @channel_4 [1, 1]
  air.channel @channel_5 [1, 1]
  func.func @two_loops(%a0: memref<*xbf16>, %b0: memref<*xbf16>, %c0m: memref<*xbf16>, %a1: memref<*xbf16>, %b1: memref<*xbf16>, %c1m: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%sx=%c1, %sy=%c1) args(%A0=%a0, %B0=%b0, %C0=%c0m, %A1=%a1, %B1=%b1, %C1=%c1m) : memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %1 = air.wait_all async
      %2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_0[%c0, %c0] (%A0[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %3 = air.wait_all async
      %4 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %3) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_1[%c0, %c0] (%B0[%o, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %5 = air.channel.get async @channel_2[%c0, %c0] (%C0[%c0, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 3 : i32} : (memref<*xbf16>)
      %6 = air.wait_all async
      %7 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %6) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_3[%c0, %c0] (%A1[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %8 = air.wait_all async
      %9 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %8) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_4[%c0, %c0] (%B1[%o, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %10 = air.channel.get async @channel_5[%c0, %c0] (%C1[%c0, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 6 : i32} : (memref<*xbf16>)
      %11 = air.segment @seg async {
        %c1_1 = arith.constant 1 : index
        %12 = air.herd @herd async tile (%x, %y) in (%hx=%c1_1, %hy=%c1_1) {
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
          %tc, %bufc = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %w = air.wait_all async [%ta, %tb, %tc]
          %l0 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %w) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_0[%x, %y] (%bufa[] [] []) {id = 7 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_1[%x, %y] (%bufb[] [] []) {id = 8 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
              memref.copy %bufb, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
          %pc = air.channel.put async [%l0] @channel_2[%x, %y] (%bufc[] [] []) {id = 9 : i32} : (memref<32x32xbf16, 2 : i32>)
          %l1 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %pc) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_3[%x, %y] (%bufa[] [] []) {id = 10 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_4[%x, %y] (%bufb[] [] []) {id = 11 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
              memref.copy %bufb, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
          %pc1 = air.channel.put async [%l1] @channel_5[%x, %y] (%bufc[] [] []) {id = 12 : i32} : (memref<32x32xbf16, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  air.channel @channel_3 [1, 1]
  air.channel @channel_4 [1, 1]
  air.channel @channel_5 [1, 1]
  func.func @two_loops_unordered(%a0: memref<*xbf16>, %b0: memref<*xbf16>, %c0m: memref<*xbf16>, %a1: memref<*xbf16>, %b1: memref<*xbf16>, %c1m: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%sx=%c1, %sy=%c1) args(%A0=%a0, %B0=%b0, %C0=%c0m, %A1=%a1, %B1=%b1, %C1=%c1m) : memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16>, memref<*xbf16> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %1 = air.wait_all async
      %2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_0[%c0, %c0] (%A0[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 1 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %3 = air.wait_all async
      %4 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %3) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_1[%c0, %c0] (%B0[%o, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 2 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %5 = air.channel.get async @channel_2[%c0, %c0] (%C0[%c0, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 3 : i32} : (memref<*xbf16>)
      %6 = air.wait_all async
      %7 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %6) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_3[%c0, %c0] (%A1[%c0, %o] [%c32, %c32] [%c64, %c1_0]) {id = 4 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %8 = air.wait_all async
      %9 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%t = %8) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %p = air.channel.put async [%t] @channel_4[%c0, %c0] (%B1[%o, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 5 : i32} : (memref<*xbf16>)
        scf.yield %p : !air.async.token
      }
      %10 = air.channel.get async @channel_5[%c0, %c0] (%C1[%c0, %c0] [%c32, %c32] [%c64, %c1_0]) {id = 6 : i32} : (memref<*xbf16>)
      %11 = air.segment @seg async {
        %c1_1 = arith.constant 1 : index
        %12 = air.herd @herd async tile (%x, %y) in (%hx=%c1_1, %hy=%c1_1) {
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
          %tc, %bufc = air.execute -> (memref<32x32xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<32x32xbf16, 2 : i32>
            air.execute_terminator %m : memref<32x32xbf16, 2 : i32>
          }
          %w = air.wait_all async [%ta, %tb, %tc]
          %l0 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %w) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_0[%x, %y] (%bufa[] [] []) {id = 7 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_1[%x, %y] (%bufb[] [] []) {id = 8 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
              memref.copy %bufb, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
          %pc = air.channel.put async [%l0] @channel_2[%x, %y] (%bufc[] [] []) {id = 9 : i32} : (memref<32x32xbf16, 2 : i32>)
          %l1 = scf.for %i = %c0_i32_2 to %c2_i32_2 step %c1_i32_2 iter_args(%t = %pc) -> (!air.async.token) : i32 {
            %ga = air.channel.get async [%t] @channel_3[%x, %y] (%bufa[] [] []) {id = 10 : i32} : (memref<32x32xbf16, 2 : i32>)
            %gb = air.channel.get async [%t] @channel_4[%x, %y] (%bufb[] [] []) {id = 11 : i32} : (memref<32x32xbf16, 2 : i32>)
            %u = air.execute [%ga, %gb] {
              memref.copy %bufa, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
              memref.copy %bufb, %bufc : memref<32x32xbf16, 2 : i32> to memref<32x32xbf16, 2 : i32>
            }
            scf.yield %u : !air.async.token
          }
          %pc1 = air.channel.put async [%l1] @channel_5[%x, %y] (%bufc[] [] []) {id = 12 : i32} : (memref<32x32xbf16, 2 : i32>)
        }
      }
    }
    return
  }
}
