//===- air_host_chain.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu2" | FileCheck %s

// The memtile channels of a host chain (air.host_chain, transfers with a
// run-time length in a loop of the segment) leave the configuration: each
// becomes a finite task in @__air_issue_templates, its BDs tagged with their
// transfer, repeated as often as the loop around them runs (2: repeat 1).

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma(%{{.*}}) {
// CHECK-NEXT: aie.end
// CHECK-NEXT: }
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK-DAG: aiex.dma_configure_task(%{{.*}}, MM2S, 0) {
// CHECK-DAG: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-DAG: aie.dma_bd(%{{.*}} : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 3 : i64
// CHECK-DAG: aie.dma_bd(%{{.*}} : memref<8x256xi32, 1 : i32> offset = 0 len = 2048) {air.host_chain = 4 : i64
// CHECK-DAG: } {air.host_chain, issue_token = true, repeat_count = 1 : i32}
module {
  air.channel @KvIn []
  air.channel @KvOut []
  air.channel @YOut []
  func.func @host_chain(%arg0: memref<8x256xi32>, %arg1: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<8x256xi32>, memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        air.channel.issue @KvIn[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvOut[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %7) -> (!air.async.token) {
          %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
            %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
          }
          %11 = air.channel.get async [%async_token, %arg12] @KvIn[] (%results[] [] []) {air.host_chain = 3 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOut[] (%results[] [] []) {air.host_chain = 4 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %async_token_4 = air.execute [%12] {
            memref.dealloc %results : memref<8x256xi32, 1 : i32>
          }
          scf.yield %12 : !air.async.token
        }
        %10 = air.herd @fwd async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token, %results = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token] @KvOut[] (%results[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
          %18 = air.channel.put async [%15] @YOut[] (%results[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %async_token_9 = air.execute [%18] {
            memref.dealloc %results : memref<256xi32, 2 : i32>
          }
        }
        air.wait_all [%9, %10] {air.segment_end}
      }
      %5 = air.channel.get async @YOut[] (%arg8[0, 0] [%1, 256] [256, 1]) {id = 6 : i32} : (memref<8x256xi32>)
    }
    return
  }
}

// -----

// Two equivalent transfers of a trip (the same buffer, the same pattern) are
// one BD: the chain is its repeating unit, run 4 times per dispatch, and the
// second transfer's issue is an alias of the first's.

// CHECK-LABEL: aie.device(npu2) @seg2
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK-DAG: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-DAG: air.host_chain_aliases = array<i64: 5, 3>
// CHECK-DAG: air.host_chain_aliases = array<i64: 6, 4>
// CHECK-DAG: repeat_count = 3 : i32
module {
  air.channel @KvIn2 []
  air.channel @KvOut2 []
  func.func @folded(%arg0: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg9=%arg2) : memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn2[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg2 async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        air.channel.issue @KvIn2[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvOut2[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        air.channel.issue @KvIn2[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 5 : i64}
        air.channel.issue @KvOut2[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 6 : i64}
        %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
          %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
          air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
        }
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %async_token) -> (!air.async.token) {
          %11 = air.channel.get async [%arg12] @KvIn2[] (%results[] [] []) {air.host_chain = 3 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOut2[] (%results[] [] []) {air.host_chain = 4 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %13 = air.channel.get async [%12] @KvIn2[] (%results[] [] []) {air.host_chain = 5 : i64, id = 4 : i32} : (memref<8x256xi32, 1 : i32>)
          %14 = air.channel.put async [%13] @KvOut2[] (%results[] [] []) {air.host_chain = 6 : i64, id = 5 : i32} : (memref<8x256xi32, 1 : i32>)
          scf.yield %14 : !air.async.token
        }
        %10 = air.herd @fwd2 async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token_5, %results_6 = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token_5] @KvOut2[] (%results_6[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
        }
        air.wait_all [%9, %10] {air.segment_end}
      }
    }
    return
  }
}

// -----

// A host chain whose fills wait for different numbers of reads: the first fill
// (sent 3 times), a fill repeated a run-time number of times (each sent 4
// times) and the last (sent once). Each is a task of its own on the channel,
// in program order; the repeated one takes a run-time repeat count from its
// issue's count. The first fill of a dispatch waits for no reads: an equal
// acquire of the lock's initial value (the last fill's reads).

// CHECK-LABEL: aie.device(npu2) @seg3
// CHECK: aie.lock(%logical_mem{{.*}}, 1) {init = 1 : i32}
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-NEXT: aie.use_lock(%[[W:.*]], Acquire, %c1_i32)
// CHECK-NEXT: aie.dma_bd({{.*}}) {air.host_chain = 3 : i64
// CHECK-NEXT: aie.use_lock(%[[R:.*]], Release, %c3_i32)
// CHECK: } {air.host_chain, issue_token = true}
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-NEXT: aie.use_lock(%[[W]], AcquireGreaterEqual, %c4_i32)
// CHECK-NEXT: aie.dma_bd({{.*}}) {air.host_chain = 4 : i64
// CHECK-NEXT: aie.use_lock(%[[R]], Release, %c4_i32)
// CHECK: } {air.host_chain, air.host_chain_runs_div = 1 : i32, air.host_chain_runs_from = array<i64: 4>, air.host_chain_runs_static = 0 : i32, issue_token = true}
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-NEXT: aie.use_lock(%[[W]], AcquireGreaterEqual, %c4_i32)
// CHECK-NEXT: aie.dma_bd({{.*}}) {air.host_chain = 5 : i64
// CHECK-NEXT: aie.use_lock(%[[R]], Release, %c1_i32)
// CHECK: } {air.host_chain, issue_token = true}
module {
  air.channel @KvIn3 []
  air.channel @KvOut3 []
  func.func @staggered(%arg0: memref<8x256xi32>, %arg2: i32, %arg3: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) args(%arg8=%arg0, %arg9=%arg2, %arg10=%arg3) : memref<8x256xi32>, i32, i32 attributes {id = 1 : i32} {
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn3[] (%arg8[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg3 async args(%arg11=%arg9, %arg12=%arg10) : i32, i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c0_3 = arith.constant 0 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %8 = arith.index_cast %arg11 : i32 to index
        %g = arith.index_cast %arg12 : i32 to index
        air.channel.issue @KvIn3[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvIn3[] length(%8) count(%g) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        air.channel.issue @KvIn3[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 5 : i64}
        %t0, %buf = air.execute -> (memref<8x256xi32, 1 : i32>) {
          %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
          air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
        }
        %f = air.channel.get async [%t0] @KvIn3[] (%buf[] [] []) {air.host_chain = 3 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
        %fs = scf.for %i = %c0_3 to %c3 step %c1_1 iter_args(%a = %f) -> (!air.async.token) {
          %p = air.channel.put async [%a] @KvOut3[] (%buf[] [] []) {id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          scf.yield %p : !air.async.token
        }
        %ms = scf.for %j = %c0_3 to %g step %c1_1 iter_args(%a = %fs) -> (!air.async.token) {
          %m = air.channel.get async [%a] @KvIn3[] (%buf[] [] []) {air.host_chain = 4 : i64, id = 4 : i32} : (memref<8x256xi32, 1 : i32>)
          %s = scf.for %i = %c0_3 to %c4 step %c1_1 iter_args(%b = %m) -> (!air.async.token) {
            %p = air.channel.put async [%b] @KvOut3[] (%buf[] [] []) {id = 5 : i32} : (memref<8x256xi32, 1 : i32>)
            scf.yield %p : !air.async.token
          }
          scf.yield %s : !air.async.token
        }
        %l = air.channel.get async [%ms] @KvIn3[] (%buf[] [] []) {air.host_chain = 5 : i64, id = 6 : i32} : (memref<8x256xi32, 1 : i32>)
        %ls = air.channel.put async [%l] @KvOut3[] (%buf[] [] []) {id = 7 : i32} : (memref<8x256xi32, 1 : i32>)
        %10 = air.herd @fwd3 async tile (%arg13, %arg14) in (%arg15=%c1_1, %arg16=%c1_1) args(%hg=%g) : index attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %n = arith.muli %hg, %c4_h : index
          %n4 = arith.addi %n, %c4_h : index
          %t1, %hb = air.execute -> (memref<8x256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<8x256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 2 : i32>
          }
          %hl = scf.for %i = %c0_h to %n4 step %c1_h iter_args(%a = %t1) -> (!air.async.token) {
            %q = air.channel.get async [%a] @KvOut3[] (%hb[] [] []) {id = 8 : i32} : (memref<8x256xi32, 2 : i32>)
            scf.yield %q : !air.async.token
          }
        }
        air.wait_all [%ls, %10] {air.segment_end}
      }
    }
    return
  }
}
