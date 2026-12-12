//===- air_channel_rerun_bd_budget.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=3 col-offset=2 device=xcve2802" -verify-diagnostics -split-input-file | FileCheck %s

// The herd of air_channel_rerun_circular_chain.mlir with trip counts 9 and 8:
// unrolled into one circular chain, its channel needs 17 BDs, more than the
// 16 a compute tile's channels share. One-shot tasks would not run again for
// the herd's second run, so this is an error rather than a fallback.

air.channel @channel_0 [1, 1]
func.func @rerun_phases() {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) {
    %1 = air.segment async {
      %c1_0 = arith.constant 1 : index
      %c0_s = arith.constant 0 : index
      %c2_s = arith.constant 2 : index
      %t0 = air.wait_all async
      %r = scf.for %w = %c0_s to %c2_s step %c1_0 iter_args(%t = %t0) -> (!air.async.token) {
      // expected-error@+2 {{the chains take 17 BDs, and the tile has 16}}
      // expected-error@+1 {{failed to generate dma bd program}}
      %2 = air.herd @herd_0 async [%t] tile (%arg8, %arg9) in (%arg10=%c1_0, %arg11=%c1_0) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 8 : index
        %c6_h = arith.constant 9 : index
        %async_token_0, %buf0 = air.execute -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %async_token_1, %buf1 = air.execute -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        // phase 0: get buf0, trip count 6
        %3 = scf.for %i = %c0_h to %c6_h step %c1_h iter_args(%d = %async_token_0) -> (!air.async.token) {
          %g = air.channel.get async [%d] @channel_0[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g : !air.async.token
        }
        // phase 1: get buf1, trip count 4
        %4 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%d = %3) -> (!air.async.token) {
          %g = air.channel.get async [%d] @channel_0[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g : !air.async.token
        }
        %async_token_d0 = air.execute [%4] {
          memref.dealloc %buf0 : memref<32x32xbf16, 2>
        }
        %async_token_d1 = air.execute [%4] {
          memref.dealloc %buf1 : memref<32x32xbf16, 2>
        }
      }
      scf.yield %2 : !air.async.token
      }
    }
  }
  return
}

// -----

// A rerun core whose nine loops, one after the other, each take its two
// buffers in turn: one rotation (one copy of its two buffers per trip of
// each loop), which the circular chain folds to its unit -- two BDs, not the
// eighteen the transfers would take one BD each.

// CHECK-LABEL: aie.device
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[BB0:.*]], ^
// CHECK: ^[[BB0]]:
// CHECK: aie.dma_bd(%[[B0:.*]] : memref<32x32xbf16, 2>
// CHECK: aie.next_bd ^[[BB1:.*]]
// CHECK: ^[[BB1]]:
// CHECK: aie.dma_bd(%[[B1:.*]] : memref<32x32xbf16, 2>
// CHECK: aie.next_bd ^[[BB0]]

air.channel @channel_1 [1, 1]
func.func @rerun_rotation() {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) {
    %1 = air.segment async {
      %c1_0 = arith.constant 1 : index
      %c0_s = arith.constant 0 : index
      %c2_s = arith.constant 2 : index
      %t0 = air.wait_all async
      %r = scf.for %w = %c0_s to %c2_s step %c1_0 iter_args(%t = %t0) -> (!air.async.token) {
      %2 = air.herd @herd_1 async [%t] tile (%arg8, %arg9) in (%arg10=%c1_0, %arg11=%c1_0) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %async_token_0, %buf0 = air.execute -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %async_token_1, %buf1 = air.execute [%async_token_0] -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %l0 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %async_token_1) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l1 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l0) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l2 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l1) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l3 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l2) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l4 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l3) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l5 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l4) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l6 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l5) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l7 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l6) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %l8 = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%d = %l7) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_1[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          %g1 = air.channel.get async [%g0] @channel_1[] (%buf1[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g1 : !air.async.token
        }
        %async_token_d0 = air.execute [%l8] {
          memref.dealloc %buf0 : memref<32x32xbf16, 2>
        }
        %async_token_d1 = air.execute [%l8] {
          memref.dealloc %buf1 : memref<32x32xbf16, 2>
        }
      }
      scf.yield %2 : !air.async.token
      }
    }
  }
  return
}

// -----

// A rerun core filling one buffer 2^26 times a run: one task, whose copies
// fold to its one BD without being unrolled first (a pointer a copy would
// take half a gigabyte).

// CHECK-LABEL: aie.device
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[BB0:.*]], ^
// CHECK: ^[[BB0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<32x32xbf16, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[BB0]]

air.channel @channel_2 [1, 1]
func.func @rerun_long_task() {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) {
    %1 = air.segment async {
      %c1_0 = arith.constant 1 : index
      %c0_s = arith.constant 0 : index
      %c2_s = arith.constant 2 : index
      %t0 = air.wait_all async
      %r = scf.for %w = %c0_s to %c2_s step %c1_0 iter_args(%t = %t0) -> (!air.async.token) {
      %2 = air.herd @herd_2 async [%t] tile (%arg8, %arg9) in (%arg10=%c1_0, %arg11=%c1_0) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %cn_h = arith.constant 67108864 : index
        %async_token_0, %buf0 = air.execute -> (memref<32x32xbf16, 2>) {
          %alloc = memref.alloc() : memref<32x32xbf16, 2>
          air.execute_terminator %alloc : memref<32x32xbf16, 2>
        }
        %l0 = scf.for %i = %c0_h to %cn_h step %c1_h iter_args(%d = %async_token_0) -> (!air.async.token) {
          %g0 = air.channel.get async [%d] @channel_2[] (%buf0[] [] []) : (memref<32x32xbf16, 2>)
          scf.yield %g0 : !air.async.token
        }
        %async_token_d = air.execute [%l0] {
          memref.dealloc %buf0 : memref<32x32xbf16, 2>
        }
      }
      scf.yield %2 : !air.async.token
      }
    }
  }
  return
}
