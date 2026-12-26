//===- air_memtile_phased_locks.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="device=npu2 row-offset=2 col-offset=0 use-lock-race-condition-fix-auto=true" | FileCheck %s

// An L2 buffer the cores send their results back into: per pass, the whole
// buffer filled from DDR (InL3), a half sent to each of two cores (ToCore),
// each core's result received into its half (FromCore), the whole buffer sent
// to DDR (OutL3). Each half has a ring of four locks, one per hand-over: the
// fill waits for the drain of both halves and hands both to the sends, each
// send hands its half to its core's result, and the drain waits for both
// results. A lock pair links one transfer on each side and cannot order these
// ten (#2769): the drain paired with the fill sent the buffer as it came.

// CHECK-LABEL: aie.device
// the drain's handovers start free (slots 0 and 1), the rest taken
// CHECK: %[[D1:.*]] = aie.lock(%[[MT:.*]], {{[0-9]+}}) {init = 1 : i32}
// CHECK: %[[D0:.*]] = aie.lock(%[[MT]], {{[0-9]+}}) {init = 1 : i32}
// CHECK-COUNT-6: aie.lock(%[[MT]], {{[0-9]+}}) {init = 0 : i32}
// CHECK: aie.memtile_dma(%[[MT]])
// the drain: both results in, then both halves handed to the fill
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%[[R1:.*]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 0)
// CHECK-NEXT: aie.use_lock(%[[R1]], Release, %c0_i32)
// CHECK: aie.use_lock(%[[R0:.*]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 4096)
// CHECK-NEXT: aie.use_lock(%[[D0]], Release, %c1_i32)
// CHECK: aie.use_lock(%[[D1]], AcquireGreaterEqual, %c1_i32) {acq_en = false}
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 0)
// CHECK-NEXT: aie.use_lock(%[[D1]], Release, %c1_i32)
// a send per half: filled, then free for its result
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%[[F0:.*]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 2048)
// CHECK-NEXT: aie.use_lock(%[[S0:.*]], Release, %c1_i32)
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%[[F1:.*]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 2048 len = 2048)
// CHECK-NEXT: aie.use_lock(%[[S1:.*]], Release, %c1_i32)
// the fill: both halves drained, then both handed to the sends
// CHECK: aie.dma_start(S2MM
// CHECK: aie.use_lock(%[[D1]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 0)
// CHECK-NEXT: aie.use_lock(%[[D1]], Release, %c0_i32)
// CHECK: aie.use_lock(%[[D0]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 4096)
// CHECK-NEXT: aie.use_lock(%[[F0]], Release, %c1_i32)
// CHECK: aie.use_lock(%[[F1]], AcquireGreaterEqual, %c1_i32) {acq_en = false}
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 0)
// CHECK-NEXT: aie.use_lock(%[[F1]], Release, %c1_i32)
// a result per half: sent, then ready for the drain
// CHECK: aie.dma_start(S2MM
// CHECK: aie.use_lock(%[[S0]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 2048)
// CHECK-NEXT: aie.use_lock(%[[R0]], Release, %c1_i32)
// CHECK: aie.dma_start(S2MM
// CHECK: aie.use_lock(%[[S1]], AcquireGreaterEqual, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 2048 len = 2048)
// CHECK-NEXT: aie.use_lock(%[[R1]], Release, %c1_i32)

air.channel @InL3 [1]
air.channel @OutL3 [1]
air.channel @ToCore [1, 2]
air.channel @FromCore [1, 2]
func.func @memrw(%arg0: memref<256x128xbf16>, %arg1: memref<256x128xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<256x128xbf16>, memref<256x128xbf16> attributes {id = 1 : i32} {
    %c1_0 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %1 = air.wait_all async
    %2 = scf.for %arg8 = %c0 to %c8 step %c1_0 iter_args(%arg9 = %1) -> (!air.async.token) {
      %6 = arith.muli %arg8, %c32 : index
      %7 = air.channel.put async [%arg9]  @InL3[%c0] (%arg6[%6, %c0] [%c32, %c128] [%c128, %c1_0]) {id = 1 : i32} : (memref<256x128xbf16>)
      scf.yield %7 : !air.async.token
    }
    %3 = air.wait_all async
    %4 = scf.for %arg8 = %c0 to %c8 step %c1_0 iter_args(%arg9 = %3) -> (!air.async.token) {
      %6 = arith.muli %arg8, %c32 : index
      %7 = air.channel.get async [%arg9]  @OutL3[%c0] (%arg7[%6, %c0] [%c32, %c128] [%c128, %c1_0]) {id = 2 : i32} : (memref<256x128xbf16>)
      scf.yield %7 : !air.async.token
    }
    %5 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 2 : i64} {
      %c2 = arith.constant 2 : index
      %c1_1 = arith.constant 1 : index
      %c8_2 = arith.constant 8 : index
      %c0_3 = arith.constant 0 : index
      %c2048 = arith.constant 2048 : index
      %6 = air.wait_all async
      %7 = scf.for %arg8 = %c0_3 to %c8_2 step %c1_1 iter_args(%arg9 = %6) -> (!air.async.token) {
        %async_token, %results = air.execute -> (memref<32x128xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<32x128xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<32x128xbf16, 1 : i32>
        }
        %9 = air.channel.get async [%async_token, %arg9]  @InL3[%c0_3] (%results[] [] []) {id = 3 : i32} : (memref<32x128xbf16, 1 : i32>)
        %10 = air.channel.put async [%9]  @ToCore[%c0_3, %c0_3] (%results[%c0_3] [%c2048] [%c1_1]) {id = 4 : i32} : (memref<32x128xbf16, 1 : i32>)
        %11 = air.channel.put async [%9]  @ToCore[%c0_3, %c1_1] (%results[%c2048] [%c2048] [%c1_1]) {id = 5 : i32} : (memref<32x128xbf16, 1 : i32>)
        %14 = air.channel.get async [%async_token, %10]  @FromCore[%c0_3, %c0_3] (%results[%c0_3] [%c2048] [%c1_1]) {id = 8 : i32} : (memref<32x128xbf16, 1 : i32>)
        %15 = air.channel.get async [%async_token, %11]  @FromCore[%c0_3, %c1_1] (%results[%c2048] [%c2048] [%c1_1]) {id = 9 : i32} : (memref<32x128xbf16, 1 : i32>)
        %18 = air.channel.put async [%14, %15]  @OutL3[%c0_3] (%results[] [] []) {id = 12 : i32} : (memref<32x128xbf16, 1 : i32>)
        %async_token_4 = air.execute [%18] {
          memref.dealloc %results : memref<32x128xbf16, 1 : i32>
        }
        scf.yield %18 : !air.async.token
      }
      %8 = air.herd @h async  tile (%arg8, %arg9) in (%arg10=%c1_1, %arg11=%c2) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_6 = arith.constant 0 : index
        %c8_7 = arith.constant 8 : index
        %c1_8 = arith.constant 1 : index
        %async_token, %results = air.execute -> (memref<2048xbf16, 2 : i32>) {
          %alloc = memref.alloc() : memref<2048xbf16, 2 : i32>
          air.execute_terminator %alloc : memref<2048xbf16, 2 : i32>
        }
        %11 = scf.for %arg12 = %c0_6 to %c8_7 step %c1_8 iter_args(%arg13 = %async_token) -> (!air.async.token) {
          %12 = air.channel.get async [%arg13]  @ToCore[%arg8, %arg9] (%results[] [] []) {id = 13 : i32} : (memref<2048xbf16, 2 : i32>)
          %14 = air.channel.put async [%12]  @FromCore[%arg8, %arg9] (%results[] [] []) {id = 14 : i32} : (memref<2048xbf16, 2 : i32>)
          scf.yield %14 : !air.async.token
        }
        %async_token_11 = air.execute [%11] {
          memref.dealloc %results : memref<2048xbf16, 2 : i32>
        }
      }
      air.wait_all [%7, %8]  {air.segment_end}
    }
  }
  return
}
