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

// The same two transfers per trip, now at run-time offsets from their own
// issues (air.host_chain_offset): the offsets may differ at run time, so each
// keeps a BD of its own; the reads out (no offset) still fold.

// CHECK-LABEL: aie.device(npu2) @seg_off
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK-DAG: aie.dma_bd({{.*}}) {air.host_chain = 3 : i64
// CHECK-DAG: aie.dma_bd({{.*}}) {air.host_chain = 5 : i64
// CHECK-DAG: air.host_chain_aliases = array<i64: 6, 4>
// CHECK-NOT: air.host_chain_aliases = array<i64: 5, 3>
module {
  air.channel @KvIn3 []
  air.channel @KvOut3 []
  func.func @offsets(%arg0: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg9=%arg2) : memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn3[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg_off async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        air.channel.issue @KvIn3[] offset(%8 : index) length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvOut3[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        air.channel.issue @KvIn3[] offset(%8 : index) length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 5 : i64}
        air.channel.issue @KvOut3[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 6 : i64}
        %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
          %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
          air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
        }
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %async_token) -> (!air.async.token) {
          %11 = air.channel.get async [%arg12] @KvIn3[] (%results[] [] []) {air.host_chain = 3 : i64, air.host_chain_offset, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOut3[] (%results[] [] []) {air.host_chain = 4 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %13 = air.channel.get async [%12] @KvIn3[] (%results[] [] []) {air.host_chain = 5 : i64, air.host_chain_offset, id = 4 : i32} : (memref<8x256xi32, 1 : i32>)
          %14 = air.channel.put async [%13] @KvOut3[] (%results[] [] []) {air.host_chain = 6 : i64, id = 5 : i32} : (memref<8x256xi32, 1 : i32>)
          scf.yield %14 : !air.async.token
        }
        %10 = air.herd @fwd3 async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token_5, %results_6 = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token_5] @KvOut3[] (%results_6[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
        }
        air.wait_all [%9, %10] {air.segment_end}
      }
    }
    return
  }
}

// -----

// The same two transfers per trip, the second with a length of its own (the
// keys of a second query pass): a BD moves one length, so the two keep a BD
// each, while the reads out (one length) still fold.

// CHECK-LABEL: aie.device(npu2) @seg_len
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK-DAG: aie.dma_bd({{.*}}) {air.host_chain = 3 : i64
// CHECK-DAG: aie.dma_bd({{.*}}) {air.host_chain = 5 : i64
// CHECK-DAG: air.host_chain_aliases = array<i64: 6, 4>
// CHECK-NOT: air.host_chain_aliases = array<i64: 5, 3>
module {
  air.channel @KvIn4 []
  air.channel @KvOut4 []
  func.func @lengths(%arg0: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg9=%arg2) : memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn4[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg_len async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        %16 = arith.addi %8, %c1_1 : index
        air.channel.issue @KvIn4[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvOut4[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        air.channel.issue @KvIn4[] length(%16) {air.host_chain, air.length_bound = 8 : i64, issue_id = 5 : i64}
        air.channel.issue @KvOut4[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 6 : i64}
        %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
          %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
          air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
        }
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %async_token) -> (!air.async.token) {
          %11 = air.channel.get async [%arg12] @KvIn4[] (%results[] [] []) {air.host_chain = 3 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOut4[] (%results[] [] []) {air.host_chain = 4 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %13 = air.channel.get async [%12] @KvIn4[] (%results[] [] []) {air.host_chain = 5 : i64, id = 4 : i32} : (memref<8x256xi32, 1 : i32>)
          %14 = air.channel.put async [%13] @KvOut4[] (%results[] [] []) {air.host_chain = 6 : i64, id = 5 : i32} : (memref<8x256xi32, 1 : i32>)
          scf.yield %14 : !air.async.token
        }
        %10 = air.herd @fwd4 async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token_5, %results_6 = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token_5] @KvOut4[] (%results_6[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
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

// -----

// A host chain of more BDs than a memtile holds active at once (24): the fills
// of one layer, a held pair then 24 streamed ones, 26 BDs. The memtile's send
// chain (2 BDs) stays whole; the fills are cut into segments of what it leaves
// (22 BDs), each a task of its own (index, count, runs per dispatch, chain)
// that the host runs one after another.

// CHECK-LABEL: aie.device(npu2) @seg_segments
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK: aiex.dma_configure_task(%{{.*}}, MM2S, 0) {
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-COUNT-22: aie.dma_bd
// CHECK: air.host_chain_segment = array<i64: 0, 2, 1, [[G:[0-9]+]]>
// CHECK: aiex.dma_configure_task(%{{.*}}, S2MM, 0) {
// CHECK-COUNT-4: aie.dma_bd
// CHECK-NOT: aie.dma_bd
// CHECK: air.host_chain_segment = array<i64: 1, 2, 1, [[G]]>
module {
  air.channel @SegIn []
  air.channel @SegMid []
  air.channel @SegOut []
  func.func @segments(%arg0: memref<106496xi8>, %arg1: memref<122880xi8>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<106496xi8>, memref<122880xi8>, i32 attributes {id = 1 : i32} {
      %1 = air.channel.put async  @SegIn[] (%arg7[] [] []) {id = 1 : i32} : (memref<106496xi8>)
      %2 = air.channel.get async  @SegOut[] (%arg8[] [] []) {id = 2 : i32} : (memref<122880xi8>)
      %3 = air.segment @seg_segments async  args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %async_token, %results = air.execute -> (memref<4x1024xi8, 1 : i32>) {
          %alloc = memref.alloc() : memref<4x1024xi8, 1 : i32>
          air.execute_terminator %alloc : memref<4x1024xi8, 1 : i32>
        }
        %async_token_1, %results_2 = air.execute -> (memref<4x1024xi8, 1 : i32>) {
          %alloc = memref.alloc() : memref<4x1024xi8, 1 : i32>
          air.execute_terminator %alloc : memref<4x1024xi8, 1 : i32>
        }
        %4 = arith.index_cast %arg10 : i32 to index
        air.channel.issue  @SegIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 3 : i64}
        air.channel.issue  @SegIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 4 : i64}
        air.channel.issue  @SegMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 5 : i64}
        air.channel.issue  @SegMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 6 : i64}
        air.channel.issue  @SegIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 7 : i64}
        air.channel.issue  @SegMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 8 : i64}
        air.channel.issue  @SegIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 9 : i64}
        air.channel.issue  @SegMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 10 : i64}
        %5 = air.channel.get async [%async_token, %async_token_1]  @SegIn[] (%results[] [] []) {air.host_chain = 3 : i64, id = 3 : i32} : (memref<4x1024xi8, 1 : i32>)
        %6 = air.channel.get async [%5]  @SegIn[] (%results_2[] [] []) {air.host_chain = 4 : i64, id = 4 : i32} : (memref<4x1024xi8, 1 : i32>)
        %7 = air.channel.put async [%6]  @SegMid[] (%results[] [] []) {air.host_chain = 5 : i64, id = 5 : i32} : (memref<4x1024xi8, 1 : i32>)
        %8 = air.channel.put async [%7]  @SegMid[] (%results_2[] [] []) {air.host_chain = 6 : i64, id = 6 : i32} : (memref<4x1024xi8, 1 : i32>)
        %9 = air.channel.put async [%8]  @SegMid[] (%results[] [] []) {air.host_chain = 5 : i64, id = 7 : i32} : (memref<4x1024xi8, 1 : i32>)
        %10 = air.channel.put async [%9]  @SegMid[] (%results_2[] [] []) {air.host_chain = 6 : i64, id = 8 : i32} : (memref<4x1024xi8, 1 : i32>)
        %11 = air.channel.put async [%8, %10]  @SegMid[] (%results[] [] []) {air.host_chain = 5 : i64, id = 9 : i32} : (memref<4x1024xi8, 1 : i32>)
        %12 = air.channel.put async [%11]  @SegMid[] (%results_2[] [] []) {air.host_chain = 6 : i64, id = 10 : i32} : (memref<4x1024xi8, 1 : i32>)
        %13 = air.channel.get async [%6, %12]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 11 : i32} : (memref<4x1024xi8, 1 : i32>)
        %14 = air.channel.put async [%12, %13]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 12 : i32} : (memref<4x1024xi8, 1 : i32>)
        %15 = air.channel.get async [%13]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 13 : i32} : (memref<4x1024xi8, 1 : i32>)
        %16 = air.channel.put async [%14, %15]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 14 : i32} : (memref<4x1024xi8, 1 : i32>)
        %17 = air.channel.get async [%15, %16]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 15 : i32} : (memref<4x1024xi8, 1 : i32>)
        %18 = air.channel.put async [%16, %17]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 16 : i32} : (memref<4x1024xi8, 1 : i32>)
        %19 = air.channel.get async [%17]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 17 : i32} : (memref<4x1024xi8, 1 : i32>)
        %20 = air.channel.put async [%18, %19]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 18 : i32} : (memref<4x1024xi8, 1 : i32>)
        %21 = air.channel.get async [%16, %19, %20]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 19 : i32} : (memref<4x1024xi8, 1 : i32>)
        %22 = air.channel.put async [%20, %21]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 20 : i32} : (memref<4x1024xi8, 1 : i32>)
        %23 = air.channel.get async [%21]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 21 : i32} : (memref<4x1024xi8, 1 : i32>)
        %24 = air.channel.put async [%22, %23]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 22 : i32} : (memref<4x1024xi8, 1 : i32>)
        %25 = air.channel.get async [%16, %20, %23, %24]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 23 : i32} : (memref<4x1024xi8, 1 : i32>)
        %26 = air.channel.put async [%24, %25]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 24 : i32} : (memref<4x1024xi8, 1 : i32>)
        %27 = air.channel.get async [%25]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 25 : i32} : (memref<4x1024xi8, 1 : i32>)
        %28 = air.channel.put async [%26, %27]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 26 : i32} : (memref<4x1024xi8, 1 : i32>)
        %29 = air.channel.get async [%27, %28]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 27 : i32} : (memref<4x1024xi8, 1 : i32>)
        %30 = air.channel.put async [%28, %29]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 28 : i32} : (memref<4x1024xi8, 1 : i32>)
        %31 = air.channel.get async [%29]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 29 : i32} : (memref<4x1024xi8, 1 : i32>)
        %32 = air.channel.put async [%30, %31]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 30 : i32} : (memref<4x1024xi8, 1 : i32>)
        %33 = air.channel.get async [%28, %31, %32]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 31 : i32} : (memref<4x1024xi8, 1 : i32>)
        %34 = air.channel.put async [%32, %33]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 32 : i32} : (memref<4x1024xi8, 1 : i32>)
        %35 = air.channel.get async [%33]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 33 : i32} : (memref<4x1024xi8, 1 : i32>)
        %36 = air.channel.put async [%34, %35]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 34 : i32} : (memref<4x1024xi8, 1 : i32>)
        %37 = air.channel.get async [%16, %20, %24, %28, %32, %35, %36]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 35 : i32} : (memref<4x1024xi8, 1 : i32>)
        %38 = air.channel.put async [%36, %37]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 36 : i32} : (memref<4x1024xi8, 1 : i32>)
        %39 = air.channel.get async [%37]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 37 : i32} : (memref<4x1024xi8, 1 : i32>)
        %40 = air.channel.put async [%38, %39]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 38 : i32} : (memref<4x1024xi8, 1 : i32>)
        %41 = air.channel.get async [%39, %40]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 39 : i32} : (memref<4x1024xi8, 1 : i32>)
        %42 = air.channel.put async [%40, %41]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 40 : i32} : (memref<4x1024xi8, 1 : i32>)
        %43 = air.channel.get async [%41]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 41 : i32} : (memref<4x1024xi8, 1 : i32>)
        %44 = air.channel.put async [%42, %43]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 42 : i32} : (memref<4x1024xi8, 1 : i32>)
        %45 = air.channel.get async [%40, %43, %44]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 43 : i32} : (memref<4x1024xi8, 1 : i32>)
        %46 = air.channel.put async [%44, %45]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 44 : i32} : (memref<4x1024xi8, 1 : i32>)
        %47 = air.channel.get async [%45]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 45 : i32} : (memref<4x1024xi8, 1 : i32>)
        %48 = air.channel.put async [%46, %47]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 46 : i32} : (memref<4x1024xi8, 1 : i32>)
        %49 = air.channel.get async [%16, %20, %24, %28, %32, %36, %40, %44, %47, %48]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 47 : i32} : (memref<4x1024xi8, 1 : i32>)
        %50 = air.channel.put async [%48, %49]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 48 : i32} : (memref<4x1024xi8, 1 : i32>)
        %51 = air.channel.get async [%49]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 49 : i32} : (memref<4x1024xi8, 1 : i32>)
        %52 = air.channel.put async [%50, %51]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 50 : i32} : (memref<4x1024xi8, 1 : i32>)
        %53 = air.channel.get async [%51, %52]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 51 : i32} : (memref<4x1024xi8, 1 : i32>)
        %54 = air.channel.put async [%52, %53]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 52 : i32} : (memref<4x1024xi8, 1 : i32>)
        %55 = air.channel.get async [%53]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 53 : i32} : (memref<4x1024xi8, 1 : i32>)
        %56 = air.channel.put async [%54, %55]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 54 : i32} : (memref<4x1024xi8, 1 : i32>)
        %57 = air.channel.get async [%52, %55, %56]  @SegIn[] (%results[] [] []) {air.host_chain = 7 : i64, id = 55 : i32} : (memref<4x1024xi8, 1 : i32>)
        %58 = air.channel.put async [%56, %57]  @SegMid[] (%results[] [] []) {air.host_chain = 8 : i64, id = 56 : i32} : (memref<4x1024xi8, 1 : i32>)
        %59 = air.channel.get async [%57]  @SegIn[] (%results_2[] [] []) {air.host_chain = 9 : i64, id = 57 : i32} : (memref<4x1024xi8, 1 : i32>)
        %60 = air.channel.put async [%58, %59]  @SegMid[] (%results_2[] [] []) {air.host_chain = 10 : i64, id = 58 : i32} : (memref<4x1024xi8, 1 : i32>)
        %async_token_3 = air.execute [%60, %52, %56, %24, %16, %20, %36, %28, %32, %48, %40, %44] {
          memref.dealloc %results_2 : memref<4x1024xi8, 1 : i32>
        }
        %async_token_4 = air.execute [%58, %50, %54, %22, %14, %18, %34, %26, %30, %46, %38, %42] {
          memref.dealloc %results : memref<4x1024xi8, 1 : i32>
        }
        %61 = air.herd @h async  tile (%arg11, %arg12) in (%arg13=%c1_0, %arg14=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c2 = arith.constant 2 : index
          %c32 = arith.constant 32 : index
          %c1024 = arith.constant 1024 : index
          %c0_i8 = arith.constant 0 : i8
          %c0 = arith.constant 0 : index
          %c120 = arith.constant 120 : index
          %async_token_5, %results_6 = air.execute -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_7, %results_8 = air.execute [%async_token_5] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_9, %results_10 = air.execute [%async_token_7] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_11, %results_12 = air.execute [%async_token_7] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %62 = air.wait_all async [%async_token_9, %async_token_11]
          %63 = air.wait_all async [%async_token_9, %async_token_11]
          %64:4 = scf.for %arg15 = %c0 to %c120 step %c2 iter_args(%arg16 = %63, %arg17 = %async_token_11, %arg18 = %62, %arg19 = %62) -> (!air.async.token, !air.async.token, !air.async.token, !air.async.token) {
            %65 = air.channel.get async [%arg16, %arg19]  @SegMid[] (%results_10[] [] []) {id = 59 : i32} : (memref<1024xi8, 2 : i32>)
            %66 = air.wait_all async [%65, %arg18]
            %67 = scf.for %arg20 = %c0 to %c1024 step %c32 iter_args(%arg21 = %66) -> (!air.async.token) {
              %async_token_17, %results_18 = air.execute [%arg21] -> (vector<32xi8>) {
                %73 = vector.transfer_read %results_10[%arg20], %c0_i8 {in_bounds = [true]} : memref<1024xi8, 2 : i32>, vector<32xi8>
                air.execute_terminator %73 : vector<32xi8>
              }
              %async_token_19 = air.execute [%async_token_17] {
                vector.transfer_write %results_18, %results_12[%arg20] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8, 2 : i32>
              }
              scf.yield %async_token_19 : !air.async.token
            }
            %68 = air.channel.put async [%arg18, %67]  @SegOut[] (%results_12[] [] []) {id = 60 : i32} : (memref<1024xi8, 2 : i32>)
            %69 = air.channel.get async [%arg18, %arg17, %65]  @SegMid[] (%results_8[] [] []) {id = 61 : i32} : (memref<1024xi8, 2 : i32>)
            %70 = air.wait_all async [%arg19, %69, %arg16]
            %71 = scf.for %arg20 = %c0 to %c1024 step %c32 iter_args(%arg21 = %70) -> (!air.async.token) {
              %async_token_17, %results_18 = air.execute [%arg21] -> (vector<32xi8>) {
                %73 = vector.transfer_read %results_8[%arg20], %c0_i8 {in_bounds = [true]} : memref<1024xi8, 2 : i32>, vector<32xi8>
                air.execute_terminator %73 : vector<32xi8>
              }
              %async_token_19 = air.execute [%async_token_17] {
                vector.transfer_write %results_18, %results_6[%arg20] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8, 2 : i32>
              }
              scf.yield %async_token_19 : !air.async.token
            }
            %72 = air.channel.put async [%68, %71]  @SegOut[] (%results_6[] [] []) {id = 62 : i32} : (memref<1024xi8, 2 : i32>)
            scf.yield %68, %72, %72, %69 : !air.async.token, !air.async.token, !air.async.token, !air.async.token
          }
          %async_token_13 = air.execute [%64#1] {
            memref.dealloc %results_10 : memref<1024xi8, 2 : i32>
          }
          %async_token_14 = air.execute [%64#1] {
            memref.dealloc %results_12 : memref<1024xi8, 2 : i32>
          }
          %async_token_15 = air.execute [%64#1] {
            memref.dealloc %results_8 : memref<1024xi8, 2 : i32>
          }
          %async_token_16 = air.execute [%64#1] {
            memref.dealloc %results_6 : memref<1024xi8, 2 : i32>
          }
        }
        air.wait_all [%async_token_3, %async_token_4, %61]  {air.segment_end}
      }
    }
    return
  }
}

// -----

// A send chain of 2 BDs that runs 768 times per dispatch, more than one push
// repeats a task (256): it holds 3 copies of its BDs and runs 256 times, one
// push.

// CHECK-LABEL: aie.device(npu2) @seg_copies
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK: aiex.dma_configure_task(%{{.*}}, MM2S, 0) {
// CHECK-COUNT-6: aie.dma_bd
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.end
// CHECK: repeat_count = 255 : i32
module {
  air.channel @CopyIn []
  air.channel @CopyMid []
  air.channel @CopyOut []
  func.func @copies(%arg0: memref<163840xi8>, %arg1: memref<2097152xi8>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<163840xi8>, memref<2097152xi8>, i32 attributes {id = 1 : i32} {
      %1 = air.channel.put async  @CopyIn[] (%arg7[] [] []) {id = 1 : i32} : (memref<163840xi8>)
      %2 = air.channel.get async  @CopyOut[] (%arg8[] [] []) {id = 2 : i32} : (memref<2097152xi8>)
      %3 = air.segment @seg_copies async  args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c60 = arith.constant 60 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 12 : index
        %c0 = arith.constant 0 : index
        %4 = arith.index_cast %arg10 : i32 to index
        %5 = air.wait_all async
        air.channel.issue  @CopyIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 3 : i64}
        air.channel.issue  @CopyIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 4 : i64}
        air.channel.issue  @CopyMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 5 : i64}
        air.channel.issue  @CopyMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 6 : i64}
        air.channel.issue  @CopyIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 7 : i64}
        air.channel.issue  @CopyMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 8 : i64}
        air.channel.issue  @CopyIn[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 9 : i64}
        air.channel.issue  @CopyMid[] length(%4) {air.host_chain, air.length_bound = 4 : i64, issue_id = 10 : i64}
        %6 = scf.for %arg11 = %c0 to %c4 step %c1_0 iter_args(%arg12 = %5) -> (!air.async.token) {
          %async_token, %results = air.execute -> (memref<4x1024xi8, 1 : i32>) {
            %alloc = memref.alloc() : memref<4x1024xi8, 1 : i32>
            air.execute_terminator %alloc : memref<4x1024xi8, 1 : i32>
          }
          %async_token_1, %results_2 = air.execute -> (memref<4x1024xi8, 1 : i32>) {
            %alloc = memref.alloc() : memref<4x1024xi8, 1 : i32>
            air.execute_terminator %alloc : memref<4x1024xi8, 1 : i32>
          }
          %8 = air.channel.get async [%async_token_1, %arg12]  @CopyIn[] (%results_2[] [] []) {air.host_chain = 3 : i64, id = 3 : i32} : (memref<4x1024xi8, 1 : i32>)
          %9 = air.channel.get async [%async_token, %8]  @CopyIn[] (%results[] [] []) {air.host_chain = 4 : i64, id = 4 : i32} : (memref<4x1024xi8, 1 : i32>)
          %10 = air.wait_all async [%async_token_1, %9]
          %11 = scf.for %arg13 = %c0 to %c60 step %c1_0 iter_args(%arg14 = %10) -> (!air.async.token) {
            %28 = air.channel.put async [%arg14]  @CopyMid[] (%results_2[] [] []) {air.host_chain = 5 : i64, id = 5 : i32} : (memref<4x1024xi8, 1 : i32>)
            %29 = air.channel.put async [%28]  @CopyMid[] (%results[] [] []) {air.host_chain = 6 : i64, id = 6 : i32} : (memref<4x1024xi8, 1 : i32>)
            scf.yield %29 : !air.async.token
          }
          %12 = air.channel.get async [%async_token, %async_token_1, %9, %11]  @CopyIn[] (%results_2[] [] []) {air.host_chain = 7 : i64, id = 7 : i32} : (memref<4x1024xi8, 1 : i32>)
          %13 = air.channel.put async [%11, %12]  @CopyMid[] (%results_2[] [] []) {air.host_chain = 8 : i64, id = 8 : i32} : (memref<4x1024xi8, 1 : i32>)
          %14 = air.channel.get async [%12]  @CopyIn[] (%results[] [] []) {air.host_chain = 9 : i64, id = 9 : i32} : (memref<4x1024xi8, 1 : i32>)
          %15 = air.channel.put async [%async_token, %async_token_1, %11, %13, %14]  @CopyMid[] (%results[] [] []) {air.host_chain = 10 : i64, id = 10 : i32} : (memref<4x1024xi8, 1 : i32>)
          %16 = air.channel.get async [%14, %15]  @CopyIn[] (%results_2[] [] []) {air.host_chain = 7 : i64, id = 11 : i32} : (memref<4x1024xi8, 1 : i32>)
          %17 = air.channel.put async [%15, %16]  @CopyMid[] (%results_2[] [] []) {air.host_chain = 8 : i64, id = 12 : i32} : (memref<4x1024xi8, 1 : i32>)
          %18 = air.channel.get async [%16]  @CopyIn[] (%results[] [] []) {air.host_chain = 9 : i64, id = 13 : i32} : (memref<4x1024xi8, 1 : i32>)
          %19 = air.channel.put async [%15, %17, %18]  @CopyMid[] (%results[] [] []) {air.host_chain = 10 : i64, id = 14 : i32} : (memref<4x1024xi8, 1 : i32>)
          %20 = air.channel.get async [%18, %19]  @CopyIn[] (%results_2[] [] []) {air.host_chain = 7 : i64, id = 15 : i32} : (memref<4x1024xi8, 1 : i32>)
          %21 = air.channel.put async [%19, %20]  @CopyMid[] (%results_2[] [] []) {air.host_chain = 8 : i64, id = 16 : i32} : (memref<4x1024xi8, 1 : i32>)
          %22 = air.channel.get async [%20]  @CopyIn[] (%results[] [] []) {air.host_chain = 9 : i64, id = 17 : i32} : (memref<4x1024xi8, 1 : i32>)
          %23 = air.channel.put async [%19, %21, %22]  @CopyMid[] (%results[] [] []) {air.host_chain = 10 : i64, id = 18 : i32} : (memref<4x1024xi8, 1 : i32>)
          %24 = air.channel.get async [%22, %23]  @CopyIn[] (%results_2[] [] []) {air.host_chain = 7 : i64, id = 19 : i32} : (memref<4x1024xi8, 1 : i32>)
          %25 = air.channel.put async [%23, %24]  @CopyMid[] (%results_2[] [] []) {air.host_chain = 8 : i64, id = 20 : i32} : (memref<4x1024xi8, 1 : i32>)
          %26 = air.channel.get async [%24]  @CopyIn[] (%results[] [] []) {air.host_chain = 9 : i64, id = 21 : i32} : (memref<4x1024xi8, 1 : i32>)
          %27 = air.channel.put async [%23, %25, %26]  @CopyMid[] (%results[] [] []) {air.host_chain = 10 : i64, id = 22 : i32} : (memref<4x1024xi8, 1 : i32>)
          %async_token_3 = air.execute [%25, %21, %17, %13, %8, %11] {
            memref.dealloc %results_2 : memref<4x1024xi8, 1 : i32>
          }
          %async_token_4 = air.execute [%9, %27] {
            memref.dealloc %results : memref<4x1024xi8, 1 : i32>
          }
          scf.yield %27 : !air.async.token
        }
        %7 = air.herd @h async  tile (%arg11, %arg12) in (%arg13=%c1_0, %arg14=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c2 = arith.constant 2 : index
          %c32 = arith.constant 32 : index
          %c1024 = arith.constant 1024 : index
          %c0_i8 = arith.constant 0 : i8
          %c0_1 = arith.constant 0 : index
          %c2048 = arith.constant 2048 : index
          %async_token, %results = air.execute -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_2, %results_3 = air.execute [%async_token] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_4, %results_5 = air.execute [%async_token_2] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %async_token_6, %results_7 = air.execute [%async_token_2] -> (memref<1024xi8, 2 : i32>) {
            %alloc = memref.alloc() : memref<1024xi8, 2 : i32>
            air.execute_terminator %alloc : memref<1024xi8, 2 : i32>
          }
          %8 = air.wait_all async [%async_token_4, %async_token_6]
          %9 = air.wait_all async [%async_token_4, %async_token_6]
          %10:4 = scf.for %arg15 = %c0_1 to %c2048 step %c2 iter_args(%arg16 = %9, %arg17 = %async_token_6, %arg18 = %8, %arg19 = %8) -> (!air.async.token, !air.async.token, !air.async.token, !air.async.token) {
            %11 = air.channel.get async [%arg16, %arg19]  @CopyMid[] (%results_5[] [] []) {id = 23 : i32} : (memref<1024xi8, 2 : i32>)
            %12 = air.wait_all async [%11, %arg18]
            %13 = scf.for %arg20 = %c0_1 to %c1024 step %c32 iter_args(%arg21 = %12) -> (!air.async.token) {
              %async_token_12, %results_13 = air.execute [%arg21] -> (vector<32xi8>) {
                %19 = vector.transfer_read %results_5[%arg20], %c0_i8 {in_bounds = [true]} : memref<1024xi8, 2 : i32>, vector<32xi8>
                air.execute_terminator %19 : vector<32xi8>
              }
              %async_token_14 = air.execute [%async_token_12] {
                vector.transfer_write %results_13, %results_7[%arg20] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8, 2 : i32>
              }
              scf.yield %async_token_14 : !air.async.token
            }
            %14 = air.channel.put async [%arg18, %13]  @CopyOut[] (%results_7[] [] []) {id = 24 : i32} : (memref<1024xi8, 2 : i32>)
            %15 = air.channel.get async [%arg18, %arg17, %11]  @CopyMid[] (%results_3[] [] []) {id = 25 : i32} : (memref<1024xi8, 2 : i32>)
            %16 = air.wait_all async [%arg19, %15, %arg16]
            %17 = scf.for %arg20 = %c0_1 to %c1024 step %c32 iter_args(%arg21 = %16) -> (!air.async.token) {
              %async_token_12, %results_13 = air.execute [%arg21] -> (vector<32xi8>) {
                %19 = vector.transfer_read %results_3[%arg20], %c0_i8 {in_bounds = [true]} : memref<1024xi8, 2 : i32>, vector<32xi8>
                air.execute_terminator %19 : vector<32xi8>
              }
              %async_token_14 = air.execute [%async_token_12] {
                vector.transfer_write %results_13, %results[%arg20] {in_bounds = [true]} : vector<32xi8>, memref<1024xi8, 2 : i32>
              }
              scf.yield %async_token_14 : !air.async.token
            }
            %18 = air.channel.put async [%14, %17]  @CopyOut[] (%results[] [] []) {id = 26 : i32} : (memref<1024xi8, 2 : i32>)
            scf.yield %14, %18, %18, %15 : !air.async.token, !air.async.token, !air.async.token, !air.async.token
          }
          %async_token_8 = air.execute [%10#1] {
            memref.dealloc %results_5 : memref<1024xi8, 2 : i32>
          }
          %async_token_9 = air.execute [%10#1] {
            memref.dealloc %results_7 : memref<1024xi8, 2 : i32>
          }
          %async_token_10 = air.execute [%10#1] {
            memref.dealloc %results_3 : memref<1024xi8, 2 : i32>
          }
          %async_token_11 = air.execute [%10#1] {
            memref.dealloc %results : memref<1024xi8, 2 : i32>
          }
        }
        air.wait_all [%6, %7]  {air.segment_end}
      }
    }
    return
  }
}
