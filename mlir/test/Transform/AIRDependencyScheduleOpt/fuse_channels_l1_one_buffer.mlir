//===- fuse_channels_l1_one_buffer.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" | FileCheck %s

// A core's two passes over a row, a block at a time into one L1 buffer, each
// block used by the pass's work before the next arrives. Time-multiplexing
// the two channels by interleaving would move the second pass's gets into the
// first loop, landing its blocks in the buffer the first pass still reads.
// The second channel is concatenated to the first instead: renamed, each get
// left in its loop.
// The memtile's two put loops, now on one channel, keep the core's order in
// tokens: the second waits for the first.
// CHECK-LABEL: @two_passes_one_buffer
// CHECK: %[[FIRST:.*]] = scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chan_a
// CHECK: %[[AFTER:.*]] = air.wait_all async [{{.*}}%[[FIRST]]{{.*}}]
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[AFTER]])
// CHECK-NEXT: air.channel.put {{.*}}@chan_a
// CHECK: air.herd
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chan_a
// CHECK-NOT: air.channel.get
// CHECK: scf.yield
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chan_a
module {
  air.channel @chan_a [1, 1]
  air.channel @chan_b [1, 1]
  func.func @two_passes_one_buffer() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %ta2, %l2 = air.execute -> (memref<128xi32, 1>) {
          %x = memref.alloc() : memref<128xi32, 1>
          air.execute_terminator %x : memref<128xi32, 1>
        }
        %pa = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %ta2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chan_a[] (%l2[%i] [%c1_s] [%c1_s]) : (memref<128xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %pb = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %ta2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chan_b[] (%l2[%i] [%c1_s] [%c1_s]) : (memref<128xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %tb, %buf = air.execute -> (memref<32xi32, 2>) {
            %x = memref.alloc() : memref<32xi32, 2>
            air.execute_terminator %x : memref<32xi32, 2>
          }
          %ga = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @chan_a[%tx, %ty] (%buf[] [] []) : (memref<32xi32, 2>)
            scf.yield %g : !air.async.token
          }
          %gb = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %ga) -> (!air.async.token) {
            %g = air.channel.get async [%t] @chan_b[%tx, %ty] (%buf[] [] []) : (memref<32xi32, 2>)
            scf.yield %g : !air.async.token
          }
          %db = air.execute [%gb] {
            memref.dealloc %buf : memref<32xi32, 2>
          }
        }
      }
    }
    return
  }
}
