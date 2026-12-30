//===- air_token_locks.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// Counting tokens (D90) become locks of the shared buffer's tile, with the
// tokens' initial counts; the cores' acquires and releases become lock
// acquires and releases in place. No producer/consumer lock is inferred.

// Two cores hand the buffer to each other (air-dependency's output).
// CHECK-LABEL: aie.device
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%[[T:.*]], {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK-DAG: aie.buffer(%[[T]]) {sym_name = "shared_l1{{[0-9]*}}"} : memref<16xi32, 2 : i32>
// CHECK-NOT: prod_lock
// CHECK-NOT: mutex_lock
// CHECK: aie.core
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[EMPTY]], Release, %{{.*}})
// CHECK: aie.core
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[FULL]], Release, %{{.*}})
// CHECK-NOT: air.token
// CHECK: airrt.segment_metadata

module {
  air.channel @xin []
  air.channel @yout []
  func.func @tok(%arg0: memref<2x16xi32>, %arg1: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg2=%arg0, %arg3=%arg1) : memref<2x16xi32>, memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.channel.put async  @xin[] (%arg2[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 1 : i32} : (memref<2x16xi32>)
      %2 = air.channel.put async [%1]  @xin[] (%arg2[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 2 : i32} : (memref<2x16xi32>)
      %3 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %6 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %7 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %8 = air.herd @h async [%async_token]  tile (%arg4, %arg5) in (%arg6=%c1_0, %arg7=%c2) args(%arg8=%results, %arg9=%6, %arg10=%7) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c16_5 = arith.constant 16 : index
          %c1_i32 = arith.constant 1 : i32
          %c2_i32 = arith.constant 2 : i32
          %9 = arith.cmpi eq, %arg5, %c0_2 : index
          %10 = scf.if %9 -> (!air.async.token) {
            %async_token_6, %results_7 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 2 : i32}
            %11 = air.wait_all async [%async_token_6]  {id = 2 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = air.channel.get async [%arg12]  @xin[] (%results_7[] [] []) {id = 3 : i32} : (memref<16xi32, 2 : i32>)
              %15 = air.token.acquire async [%14]  %arg10
              %16 = air.wait_all async [%15]  {id = 1 : i32}
              %17 = scf.for %arg13 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg14 = %16) -> (!air.async.token) {
                %async_token_9, %results_10 = air.execute [%arg14] -> (i32) {
                  %22 = memref.load %results_7[%arg13] : memref<16xi32, 2 : i32>
                  air.execute_terminator %22 : i32
                } {id = 3 : i32}
                air.wait_all [%async_token_9] 
                %20 = arith.addi %results_10, %c1_i32 : i32
                %async_token_11 = air.execute [%async_token_9] {
                  memref.store %20, %arg8[%arg13] : memref<16xi32, 2 : i32>
                } {id = 4 : i32}
                %21 = air.wait_all async [%async_token_11]  {id = 7 : i32}
                scf.yield %21 : !air.async.token
              }
              %18 = air.token.release async [%17]  %arg9
              %19 = air.wait_all async [%18]  {id = 8 : i32}
              scf.yield %19 : !air.async.token
            }
            %async_token_8 = air.execute [%12] {
              memref.dealloc %results_7 : memref<16xi32, 2 : i32>
            } {id = 5 : i32}
            %13 = air.wait_all async [%async_token_8]  {id = 9 : i32}
            scf.yield %13 : !air.async.token
          } else {
            %async_token_6, %results_7 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 6 : i32}
            %11 = air.wait_all async [%async_token_6]  {id = 4 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = air.token.acquire async [%arg12]  %arg9
              %15 = air.wait_all async [%14]  {id = 3 : i32}
              %16 = scf.for %arg13 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg14 = %15) -> (!air.async.token) {
                %async_token_9, %results_10 = air.execute [%arg14] -> (i32) {
                  %22 = memref.load %arg8[%arg13] : memref<16xi32, 2 : i32>
                  air.execute_terminator %22 : i32
                } {id = 7 : i32}
                air.wait_all [%async_token_9] 
                %20 = arith.muli %results_10, %c2_i32 : i32
                %async_token_11 = air.execute [%async_token_9] {
                  memref.store %20, %results_7[%arg13] : memref<16xi32, 2 : i32>
                } {id = 8 : i32}
                %21 = air.wait_all async [%async_token_11]  {id = 10 : i32}
                scf.yield %21 : !air.async.token
              }
              %17 = air.token.release async [%16]  %arg10
              %18 = air.channel.put async [%17]  @yout[] (%results_7[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
              %19 = air.wait_all async [%18]  {id = 11 : i32}
              scf.yield %19 : !air.async.token
            }
            %async_token_8 = air.execute [%12] {
              memref.dealloc %results_7 : memref<16xi32, 2 : i32>
            } {id = 9 : i32}
            %13 = air.wait_all async [%async_token_8]  {id = 12 : i32}
            scf.yield %13 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%8] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 10 : i32}
      }
      %4 = air.channel.get async  @yout[] (%arg3[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 5 : i32} : (memref<2x16xi32>)
      %5 = air.channel.get async [%4]  @yout[] (%arg3[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 6 : i32} : (memref<2x16xi32>)
    }
    return
  }
}

// -----

// One core writes the buffer; the other core's DMA sends it. The acquire and
// release around the put are its buffer descriptor's: the DMA waits for the
// writer, and gives the buffer back once it has read it.
// CHECK-LABEL: aie.device
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%[[T:.*]], {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK: aie.mem(%[[T]])
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<16xi32, 2 : i32>
// CHECK-NEXT: aie.use_lock(%[[EMPTY]], Release, %{{.*}})

module {
  air.channel @yout []
  func.func @tok2(%arg0: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %4 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %5 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %6 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c2) args(%arg6=%results, %arg7=%4, %arg8=%5) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c8 = arith.constant 8 : index
          %c16_5 = arith.constant 16 : index
          %c100_i32 = arith.constant 100 : i32
          %c1000_i32 = arith.constant 1000 : i32
          %7 = arith.cmpi eq, %arg3, %c0_2 : index
          %8 = scf.if %7 -> (!air.async.token) {
            %9 = air.wait_all async  {id = 1 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %12 = arith.index_cast %arg9 : index to i32
              %13 = arith.muli %12, %c1000_i32 : i32
              %14 = air.token.acquire async [%arg10]  %arg7
              %15 = air.channel.put async [%14]  @yout[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
              %16 = air.token.release async [%15]  %arg8
              %17 = air.wait_all async [%16]  {id = 6 : i32}
              scf.yield %17 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 7 : i32}
            scf.yield %11 : !air.async.token
          } else {
            %9 = air.wait_all async  {id = 3 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %12 = arith.index_cast %arg9 : index to i32
              %13 = arith.muli %12, %c1000_i32 : i32
              %14 = arith.addi %13, %c100_i32 : i32
              %15 = air.token.acquire async [%arg10]  %arg8
              %16 = air.wait_all async [%15]  {id = 2 : i32}
              %17 = scf.for %arg11 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg12 = %16) -> (!air.async.token) {
                %20 = arith.index_cast %arg11 : index to i32
                %21 = arith.addi %14, %20 : i32
                %async_token_6 = air.execute [%arg12] {
                  memref.store %21, %arg6[%arg11] : memref<16xi32, 2 : i32>
                } {id = 2 : i32}
                %22 = air.wait_all async [%async_token_6]  {id = 8 : i32}
                scf.yield %22 : !air.async.token
              }
              %18 = air.token.release async [%17]  %arg7
              %19 = air.wait_all async [%18]  {id = 9 : i32}
              scf.yield %19 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 10 : i32}
            scf.yield %11 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%6] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 3 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 2 : i32} : (memref<2x16xi32>)
      %3 = air.channel.get async [%2]  @yout[] (%arg1[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 3 : i32} : (memref<2x16xi32>)
    }
    return
  }
}

// -----

// Two writers, a part each, and a DMA that sends the buffer: a pair of tokens
// per writer, and a transfer per part, each between its writer's tokens. Each
// buffer descriptor takes and gives its writer's locks.
// CHECK-LABEL: aie.device
// CHECK: aie.mem
// CHECK: aie.use_lock(%[[F1:.*]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<16xi32, 2 : i32> offset = 0 len = 8)
// CHECK-NEXT: aie.use_lock(%[[E1:.*]], Release, %{{.*}})
// CHECK: aie.use_lock(%[[F2:.*]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<16xi32, 2 : i32> offset = 8 len = 8)
// CHECK-NEXT: aie.use_lock(%[[E2:.*]], Release, %{{.*}})

module {
  air.channel @yout []
  func.func @tok4(%arg0: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %4 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %5 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %6 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %7 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %8 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c2) args(%arg6=%results, %arg7=%4, %arg8=%5, %arg9=%6, %arg10=%7) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c8 = arith.constant 8 : index
          %c16_5 = arith.constant 16 : index
          %c100_i32 = arith.constant 100 : i32
          %c1000_i32 = arith.constant 1000 : i32
          %9 = arith.cmpi eq, %arg3, %c0_2 : index
          %10 = scf.if %9 -> (!air.async.token) {
            %11 = air.wait_all async  {id = 2 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = arith.index_cast %arg11 : index to i32
              %15 = arith.muli %14, %c1000_i32 : i32
              %16 = air.token.acquire async [%arg12]  %arg8
              %17 = air.wait_all async [%16]  {id = 1 : i32}
              %18 = scf.for %arg13 = %c0_2 to %c8 step %c1_3 iter_args(%arg14 = %17) -> (!air.async.token) {
                %27 = arith.index_cast %arg13 : index to i32
                %28 = arith.addi %15, %27 : i32
                %async_token_6 = air.execute [%arg14] {
                  memref.store %28, %arg6[%arg13] : memref<16xi32, 2 : i32>
                } {id = 2 : i32}
                %29 = air.wait_all async [%async_token_6]  {id = 7 : i32}
                scf.yield %29 : !air.async.token
              }
              %19 = air.token.release async [%18]  %arg7
              %20 = air.token.acquire async [%19]  %arg7
              %21 = air.channel.put async [%20]  @yout[] (%arg6[%c0_2] [%c8] [%c1_3]) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
              %22 = air.token.release async [%21]  %arg8
              %23 = air.token.acquire async [%22]  %arg9
              %24 = air.channel.put async [%23]  @yout[] (%arg6[%c8] [%c8] [%c1_3]) {id = 2 : i32} : (memref<16xi32, 2 : i32>)
              %25 = air.token.release async [%24]  %arg10
              %26 = air.wait_all async [%25]  {id = 8 : i32}
              scf.yield %26 : !air.async.token
            }
            %13 = air.wait_all async [%12]  {id = 9 : i32}
            scf.yield %13 : !air.async.token
          } else {
            %11 = air.wait_all async  {id = 4 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = arith.index_cast %arg11 : index to i32
              %15 = arith.muli %14, %c1000_i32 : i32
              %16 = arith.addi %15, %c100_i32 : i32
              %17 = air.token.acquire async [%arg12]  %arg10
              %18 = air.wait_all async [%17]  {id = 3 : i32}
              %19 = scf.for %arg13 = %c8 to %c16_5 step %c1_3 iter_args(%arg14 = %18) -> (!air.async.token) {
                %22 = arith.index_cast %arg13 : index to i32
                %23 = arith.addi %16, %22 : i32
                %async_token_6 = air.execute [%arg14] {
                  memref.store %23, %arg6[%arg13] : memref<16xi32, 2 : i32>
                } {id = 3 : i32}
                %24 = air.wait_all async [%async_token_6]  {id = 10 : i32}
                scf.yield %24 : !air.async.token
              }
              %20 = air.token.release async [%19]  %arg9
              %21 = air.wait_all async [%20]  {id = 11 : i32}
              scf.yield %21 : !air.async.token
            }
            %13 = air.wait_all async [%12]  {id = 12 : i32}
            scf.yield %13 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%8] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 3 : i32} : (memref<2x16xi32>)
      %3 = air.channel.get async [%2]  @yout[] (%arg1[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 4 : i32} : (memref<2x16xi32>)
    }
    return
  }
}

// -----

// The DMA would take 2 from the token its writer acquires 1 of, starting at
// 1: its buffer descriptor takes and gives that initial count.

module {
  air.channel @yout []
  func.func @tok2(%arg0: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %4 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %5 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %6 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c2) args(%arg6=%results, %arg7=%4, %arg8=%5) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c8 = arith.constant 8 : index
          %c16_5 = arith.constant 16 : index
          %c100_i32 = arith.constant 100 : i32
          %c1000_i32 = arith.constant 1000 : i32
          %7 = arith.cmpi eq, %arg3, %c0_2 : index
          %8 = scf.if %7 -> (!air.async.token) {
            %9 = air.wait_all async  {id = 1 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %12 = arith.index_cast %arg9 : index to i32
              %13 = arith.muli %12, %c1000_i32 : i32
              %14 = air.token.acquire async [%arg10]  %arg7 amount(2)
              // expected-error@+1 {{transfers a buffer with counting tokens with an acquire of 2 and a release of 1}}
              %15 = air.channel.put async [%14]  @yout[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
              %16 = air.token.release async [%15]  %arg8
              %17 = air.wait_all async [%16]  {id = 6 : i32}
              scf.yield %17 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 7 : i32}
            scf.yield %11 : !air.async.token
          } else {
            %9 = air.wait_all async  {id = 3 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %12 = arith.index_cast %arg9 : index to i32
              %13 = arith.muli %12, %c1000_i32 : i32
              %14 = arith.addi %13, %c100_i32 : i32
              %15 = air.token.acquire async [%arg10]  %arg8
              %16 = air.wait_all async [%15]  {id = 2 : i32}
              %17 = scf.for %arg11 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg12 = %16) -> (!air.async.token) {
                %20 = arith.index_cast %arg11 : index to i32
                %21 = arith.addi %14, %20 : i32
                %async_token_6 = air.execute [%arg12] {
                  memref.store %21, %arg6[%arg11] : memref<16xi32, 2 : i32>
                } {id = 2 : i32}
                %22 = air.wait_all async [%async_token_6]  {id = 8 : i32}
                scf.yield %22 : !air.async.token
              }
              %18 = air.token.release async [%17]  %arg7
              %19 = air.wait_all async [%18]  {id = 9 : i32}
              scf.yield %19 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 10 : i32}
            scf.yield %11 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%6] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 3 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 2 : i32} : (memref<2x16xi32>)
      %3 = air.channel.get async [%2]  @yout[] (%arg1[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 3 : i32} : (memref<2x16xi32>)
    }
    return
  }
}

// -----

// A token bound to a view of the buffer, and a core that only acquires it (to
// order its own work after the writer's) and never touches the buffer: still
// a lock of the buffer's tile, which that core uses too.
// CHECK-LABEL: aie.device
// CHECK: %[[DONE:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token0"}
// CHECK-DAG: aie.use_lock(%[[DONE]], AcquireGreaterEqual, %{{.*}})
// CHECK-DAG: aie.use_lock(%[[DONE]], Release, %{{.*}})
module {
  air.channel @yout []
  func.func @tokonly(%arg0: memref<16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        air.wait_all [%async_token] 
        %subview = memref.subview %results[0] [16] [1] : memref<16xi32, 2 : i32> to memref<16xi32, strided<[1]>, 2 : i32>
        %3 = air.token.alloc %subview : memref<16xi32, strided<[1]>, 2 : i32>
        %4 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%results, %arg7=%3) : memref<16xi32, 2 : i32>, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c5_i32 = arith.constant 5 : i32
          %5 = arith.cmpi eq, %arg3, %c0 : index
          %6 = scf.if %5 -> (!air.async.token) {
            %7 = air.wait_all async  {id = 1 : i32}
            %8 = scf.for %arg8 = %c0 to %c16 step %c1_1 iter_args(%arg9 = %7) -> (!air.async.token) {
              %async_token_2 = air.execute [%arg9] {
                memref.store %c5_i32, %arg6[%arg8] : memref<16xi32, 2 : i32>
              } {id = 2 : i32}
              %11 = air.wait_all async [%async_token_2]  {id = 5 : i32}
              scf.yield %11 : !air.async.token
            }
            %9 = air.token.release async [%8]  %arg7
            %10 = air.wait_all async [%9]  {id = 6 : i32}
            scf.yield %10 : !air.async.token
          } else {
            %async_token_2, %results_3 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 3 : i32}
            %7 = air.token.acquire async  %arg7
            %8 = air.wait_all async [%async_token_2, %7]  {id = 2 : i32}
            %9 = scf.for %arg8 = %c0 to %c16 step %c1_1 iter_args(%arg9 = %8) -> (!air.async.token) {
              %async_token_5 = air.execute [%arg9] {
                memref.store %c5_i32, %results_3[%arg8] : memref<16xi32, 2 : i32>
              } {id = 4 : i32}
              %12 = air.wait_all async [%async_token_5]  {id = 7 : i32}
              scf.yield %12 : !air.async.token
            }
            %10 = air.channel.put async [%9]  @yout[] (%results_3[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
            %async_token_4 = air.execute [%10] {
              memref.dealloc %results_3 : memref<16xi32, 2 : i32>
            } {id = 5 : i32}
            %11 = air.wait_all async [%async_token_4]  {id = 8 : i32}
            scf.yield %11 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%4] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 6 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[] [] []) {id = 2 : i32} : (memref<16xi32>)
    }
    return
  }
}

// -----

// The sending core writes its part before the transfer without releasing it
// into the token the transfer acquires: the DMA would not wait for it.
module {
  air.channel @out []
  func.func private @flush(memref<8xi32, strided<[1], offset: ?>, 2 : i32>) attributes {link_with = "k.o"}
  func.func @two_w(%arg0: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.segment @s async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %4 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %5 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %6 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c2) args(%arg6=%results, %arg7=%4, %arg8=%5) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c8 = arith.constant 8 : index
          %7 = arith.cmpi eq, %arg3, %c0_2 : index
          %8 = scf.if %7 -> (!air.async.token) {
            %9 = air.wait_all async  {id = 1 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %subview = memref.subview %arg6[%c0_2] [8] [1] : memref<16xi32, 2 : i32> to memref<8xi32, strided<[1], offset: ?>, 2 : i32>
              // expected-note@+1 {{this access}}
              %async_token_5 = air.execute [%arg10] {
                func.call @flush(%subview) : (memref<8xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
              } {id = 2 : i32}
              %12 = air.token.acquire async [%async_token_5]  %arg7
              // expected-error@+1 {{becomes a DMA transfer of a buffer with counting tokens, which waits for the token it acquires only}}
              %13 = air.channel.put async [%12]  @out[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
              %14 = air.token.release async [%13]  %arg8
              %15 = air.wait_all async [%14]  {id = 6 : i32}
              scf.yield %15 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 7 : i32}
            scf.yield %11 : !air.async.token
          } else {
            %9 = air.wait_all async  {id = 2 : i32}
            %10 = scf.for %arg9 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg10 = %9) -> (!air.async.token) {
              %12 = air.token.acquire async [%arg10]  %arg8
              %subview = memref.subview %arg6[%c8] [8] [1] : memref<16xi32, 2 : i32> to memref<8xi32, strided<[1], offset: ?>, 2 : i32>
              %async_token_5 = air.execute [%12] {
                func.call @flush(%subview) : (memref<8xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
              } {id = 3 : i32}
              %13 = air.token.release async [%async_token_5]  %arg7
              %14 = air.wait_all async [%13]  {id = 8 : i32}
              scf.yield %14 : !air.async.token
            }
            %11 = air.wait_all async [%10]  {id = 9 : i32}
            scf.yield %11 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%6] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
      %2 = air.wait_all async  {id = 5 : i32}
      %3 = scf.for %arg2 = %c0 to %c1 step %c1 iter_args(%arg3 = %2) -> (!air.async.token) {
        %4 = air.channel.get async [%arg3]  @out[] (%arg1[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 2 : i32} : (memref<2x16xi32>)
        %5 = air.channel.get async [%4]  @out[] (%arg1[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 3 : i32} : (memref<2x16xi32>)
        %6 = air.wait_all async [%5]  {id = 10 : i32}
        scf.yield %6 : !air.async.token
      }
    }
    return
  }
}

// -----

// The sending core writes the buffer after the transfer without acquiring
// the token the transfer releases: it would not wait for the DMA.
module {
  air.channel @yout []
  func.func @after_write(%arg0: memref<16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %5 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%results, %arg7=%3, %arg8=%4) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c5_i32 = arith.constant 5 : i32
          %6 = arith.cmpi eq, %arg3, %c0 : index
          %7 = scf.if %6 -> (!air.async.token) {
            %8 = air.token.acquire async  %arg7
            // expected-error@+1 {{becomes a DMA transfer of a buffer with counting tokens, which the core does not wait for}}
            %9 = air.channel.put async [%8]  @yout[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
            %10 = air.token.release async [%9]  %arg8
            %11 = air.wait_all async [%10]  {id = 1 : i32}
            %12 = scf.for %arg9 = %c0 to %c16 step %c1_1 iter_args(%arg10 = %11) -> (!air.async.token) {
              // expected-note@+1 {{this access}}
              %async_token_2 = air.execute [%arg10] {
                memref.store %c5_i32, %arg6[%arg9] : memref<16xi32, 2 : i32>
              } {id = 2 : i32}
              %14 = air.wait_all async [%async_token_2]  {id = 5 : i32}
              scf.yield %14 : !air.async.token
            }
            %13 = air.wait_all async [%12]  {id = 6 : i32}
            scf.yield %13 : !air.async.token
          } else {
            %8 = air.token.acquire async  %arg8
            %9 = air.wait_all async [%8]  {id = 2 : i32}
            %10 = scf.for %arg9 = %c0 to %c16 step %c1_1 iter_args(%arg10 = %9) -> (!air.async.token) {
              %async_token_2 = air.execute [%arg10] {
                memref.store %c5_i32, %arg6[%arg9] : memref<16xi32, 2 : i32>
              } {id = 3 : i32}
              %13 = air.wait_all async [%async_token_2]  {id = 7 : i32}
              scf.yield %13 : !air.async.token
            }
            %11 = air.token.release async [%10]  %arg7
            %12 = air.wait_all async [%11]  {id = 8 : i32}
            scf.yield %12 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%5] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[] [] []) {id = 2 : i32} : (memref<16xi32>)
    }
    return
  }
}

// -----

// A lock holds 63 at most on npu2.
module {
  air.channel @xin []
  air.channel @yout []
  func.func @tok(%arg0: memref<2x16xi32>, %arg1: memref<2x16xi32>) {
    %0 = air.launch async () in () args(%arg2=%arg0, %arg3=%arg1) : memref<2x16xi32>, memref<2x16xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.channel.put async  @xin[] (%arg2[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 1 : i32} : (memref<2x16xi32>)
      %2 = air.channel.put async [%1]  @xin[] (%arg2[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 2 : i32} : (memref<2x16xi32>)
      %3 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %6 = air.token.alloc %results : memref<16xi32, 2 : i32>
        // expected-error@+1 {{'air.token.alloc' op starts at 64; a lock of this device holds 63 at most}}
        %7 = air.token.alloc %results init(64) : memref<16xi32, 2 : i32>
        %8 = air.herd @h async [%async_token]  tile (%arg4, %arg5) in (%arg6=%c1_0, %arg7=%c2) args(%arg8=%results, %arg9=%6, %arg10=%7) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0_2 = arith.constant 0 : index
          %c1_3 = arith.constant 1 : index
          %c2_4 = arith.constant 2 : index
          %c16_5 = arith.constant 16 : index
          %c1_i32 = arith.constant 1 : i32
          %c2_i32 = arith.constant 2 : i32
          %9 = arith.cmpi eq, %arg5, %c0_2 : index
          %10 = scf.if %9 -> (!air.async.token) {
            %async_token_6, %results_7 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 2 : i32}
            %11 = air.wait_all async [%async_token_6]  {id = 2 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = air.channel.get async [%arg12]  @xin[] (%results_7[] [] []) {id = 3 : i32} : (memref<16xi32, 2 : i32>)
              %15 = air.token.acquire async [%14]  %arg10
              %16 = air.wait_all async [%15]  {id = 1 : i32}
              %17 = scf.for %arg13 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg14 = %16) -> (!air.async.token) {
                %async_token_9, %results_10 = air.execute [%arg14] -> (i32) {
                  %22 = memref.load %results_7[%arg13] : memref<16xi32, 2 : i32>
                  air.execute_terminator %22 : i32
                } {id = 3 : i32}
                air.wait_all [%async_token_9] 
                %20 = arith.addi %results_10, %c1_i32 : i32
                %async_token_11 = air.execute [%async_token_9] {
                  memref.store %20, %arg8[%arg13] : memref<16xi32, 2 : i32>
                } {id = 4 : i32}
                %21 = air.wait_all async [%async_token_11]  {id = 7 : i32}
                scf.yield %21 : !air.async.token
              }
              %18 = air.token.release async [%17]  %arg9
              %19 = air.wait_all async [%18]  {id = 8 : i32}
              scf.yield %19 : !air.async.token
            }
            %async_token_8 = air.execute [%12] {
              memref.dealloc %results_7 : memref<16xi32, 2 : i32>
            } {id = 5 : i32}
            %13 = air.wait_all async [%async_token_8]  {id = 9 : i32}
            scf.yield %13 : !air.async.token
          } else {
            %async_token_6, %results_7 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 6 : i32}
            %11 = air.wait_all async [%async_token_6]  {id = 4 : i32}
            %12 = scf.for %arg11 = %c0_2 to %c2_4 step %c1_3 iter_args(%arg12 = %11) -> (!air.async.token) {
              %14 = air.token.acquire async [%arg12]  %arg9
              %15 = air.wait_all async [%14]  {id = 3 : i32}
              %16 = scf.for %arg13 = %c0_2 to %c16_5 step %c1_3 iter_args(%arg14 = %15) -> (!air.async.token) {
                %async_token_9, %results_10 = air.execute [%arg14] -> (i32) {
                  %22 = memref.load %arg8[%arg13] : memref<16xi32, 2 : i32>
                  air.execute_terminator %22 : i32
                } {id = 7 : i32}
                air.wait_all [%async_token_9] 
                %20 = arith.muli %results_10, %c2_i32 : i32
                %async_token_11 = air.execute [%async_token_9] {
                  memref.store %20, %results_7[%arg13] : memref<16xi32, 2 : i32>
                } {id = 8 : i32}
                %21 = air.wait_all async [%async_token_11]  {id = 10 : i32}
                scf.yield %21 : !air.async.token
              }
              %17 = air.token.release async [%16]  %arg10
              %18 = air.channel.put async [%17]  @yout[] (%results_7[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
              %19 = air.wait_all async [%18]  {id = 11 : i32}
              scf.yield %19 : !air.async.token
            }
            %async_token_8 = air.execute [%12] {
              memref.dealloc %results_7 : memref<16xi32, 2 : i32>
            } {id = 9 : i32}
            %13 = air.wait_all async [%async_token_8]  {id = 12 : i32}
            scf.yield %13 : !air.async.token
          }
        }
        %async_token_1 = air.execute [%8] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 10 : i32}
      }
      %4 = air.channel.get async  @yout[] (%arg3[%c0, %c0] [%c1, %c16] [%c16, %c1]) {id = 5 : i32} : (memref<2x16xi32>)
      %5 = air.channel.get async [%4]  @yout[] (%arg3[%c1, %c0] [%c1, %c16] [%c16, %c1]) {id = 6 : i32} : (memref<2x16xi32>)
    }
    return
  }
}

// -----

// The sending core acquires "empty" before it writes, but writes again after
// the transfer releases "empty" without acquiring it again: the earlier
// acquire does not make that write wait for the DMA.
module {
  air.channel @yout []
  func.func @rewrite_after(%arg0: memref<16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %5 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%results, %arg7=%3, %arg8=%4) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c5_i32 = arith.constant 5 : i32
          %6 = arith.cmpi eq, %arg3, %c0 : index
          %7 = scf.if %6 -> (!air.async.token) {
            %8 = air.token.acquire async  %arg8
            %9 = scf.for %arg9 = %c0 to %c16 step %c1_1 iter_args(%arg10 = %8) -> (!air.async.token) {
              %async_token_2 = air.execute [%arg10] {
                memref.store %c5_i32, %arg6[%arg9] : memref<16xi32, 2 : i32>
              } {id = 2 : i32}
              %16 = air.wait_all async [%async_token_2]  {id = 5 : i32}
              scf.yield %16 : !air.async.token
            }
            %10 = air.token.release async [%9]  %arg7
            %11 = air.token.acquire async [%10]  %arg7
            // expected-error@+1 {{becomes a DMA transfer of a buffer with counting tokens, which the core does not wait for}}
            %12 = air.channel.put async [%11]  @yout[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
            %13 = air.token.release async [%12]  %arg8
            %14 = scf.for %arg9 = %c0 to %c16 step %c1_1 iter_args(%arg10 = %13) -> (!air.async.token) {
              // expected-note@+1 {{this access}}
              %async_token_2 = air.execute [%arg10] {
                memref.store %c5_i32, %arg6[%arg9] : memref<16xi32, 2 : i32>
              } {id = 3 : i32}
              %16 = air.wait_all async [%async_token_2]  {id = 6 : i32}
              scf.yield %16 : !air.async.token
            }
            %15 = air.wait_all async [%14]  {id = 7 : i32}
            scf.yield %15 : !air.async.token
          } else {
            %8 = air.wait_all async  {id = 8 : i32}
            scf.yield %8 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%5] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[] [] []) {id = 2 : i32} : (memref<16xi32>)
    }
    return
  }
}

// -----

// A cascade transfer of the buffer is the core's own access, not its DMA's:
// the acquire and release around it stay with the core.
// CHECK-LABEL: aie.device
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token{{[0-9]+}}"}
// CHECK: aie.core
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.put_cascade
// CHECK: aie.use_lock(%[[EMPTY]], Release, %{{.*}})
// CHECK: aie.core
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[FULL]], Release, %{{.*}})
// CHECK: aie.get_cascade
module {
  air.channel @casc [1] {channel_type = "npu_cascade"}
  func.func @cascade(%arg0: memref<16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %5 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%results, %arg7=%3, %arg8=%4) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c5_i32 = arith.constant 5 : i32
          %6 = arith.cmpi eq, %arg3, %c1_1 : index
          %7 = scf.if %6 -> (!air.async.token) {
            %8 = air.token.acquire async  %arg7
            %9 = air.channel.put async [%8]  @casc[%c0] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
            %10 = air.token.release async [%9]  %arg8
            scf.yield %10 : !air.async.token
          } else {
            %8 = air.token.acquire async  %arg8
            %9 = scf.for %arg9 = %c0 to %c16 step %c1_1 iter_args(%arg10 = %8) -> (!air.async.token) {
              %async_token_2 = air.execute [%arg10] {
                memref.store %c5_i32, %arg6[%arg9] : memref<16xi32, 2 : i32>
              } {id = 2 : i32}
              %13 = air.wait_all async [%async_token_2]  {id = 5 : i32}
              scf.yield %13 : !air.async.token
            }
            %10 = air.token.release async [%9]  %arg7
            %async_token_3, %results_4 = air.execute -> (memref<16xi32, 2 : i32>) {
              %alloc = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %alloc : memref<16xi32, 2 : i32>
            } {id = 3 : i32}
            %11 = air.channel.get async [%10, %async_token_3]  @casc[%c0] (%results_4[] [] []) {id = 2 : i32} : (memref<16xi32, 2 : i32>)
            %async_token_5 = air.execute [%11] {
              memref.dealloc %results_4 : memref<16xi32, 2 : i32>
            } {id = 4 : i32}
            scf.yield %async_token_5 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%5] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 5 : i32}
      }
    }
    return
  }
}

// -----

// A herd that takes a buffer's token but not the buffer: it orders other work
// with it, and the buffer is still shared, with the token as its lock.
// CHECK-LABEL: aie.device
// CHECK: %[[DONE:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token0"}
// CHECK-DAG: aie.use_lock(%[[DONE]], AcquireGreaterEqual, %{{.*}})
// CHECK-DAG: aie.use_lock(%[[DONE]], Release, %{{.*}})
// CHECK-NOT: air.token
// CHECK: airrt.segment_metadata
module {
  func.func @token_only_herd() {
    %0 = air.launch async () in () attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg7=%3) : !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %5 = arith.cmpi eq, %arg3, %c0 : index
          %6 = scf.if %5 -> (!air.async.token) {
            %7 = air.token.release async  %arg7
            scf.yield %7 : !air.async.token
          } else {
            %7 = air.token.acquire async  %arg7
            scf.yield %7 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%4] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
    }
    return
  }
}

// -----

// The herd takes a view of the buffer and a token bound to that view, and no
// core takes the buffer itself: the view's buffer gets the token's lock.
// CHECK-LABEL: aie.device
// CHECK: %[[DONE:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token0"}
// CHECK-DAG: aie.use_lock(%[[DONE]], AcquireGreaterEqual, %{{.*}})
// CHECK-DAG: aie.use_lock(%[[DONE]], Release, %{{.*}})
// CHECK-NOT: air.token
// CHECK: airrt.segment_metadata
module {
  func.func @view_and_token() {
    %0 = air.launch async () in () attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<32xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<32xi32, 2 : i32>
          air.execute_terminator %alloc : memref<32xi32, 2 : i32>
        } {id = 1 : i32}
        air.wait_all [%async_token]
        %subview = memref.subview %results[0] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1]>, 2 : i32>
        %3 = air.token.alloc %subview : memref<16xi32, strided<[1]>, 2 : i32>
        %4 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%subview, %arg7=%3) : memref<16xi32, strided<[1]>, 2 : i32>, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c5_i32 = arith.constant 5 : i32
          %5 = arith.cmpi eq, %arg3, %c0 : index
          %6 = scf.if %5 -> (!air.async.token) {
            %7 = air.wait_all async  {id = 1 : i32}
            %8 = scf.for %arg8 = %c0 to %c16 step %c1_1 iter_args(%arg9 = %7) -> (!air.async.token) {
              %async_token_2 = air.execute [%arg9] {
                memref.store %c5_i32, %arg6[%arg8] : memref<16xi32, strided<[1]>, 2 : i32>
              } {id = 2 : i32}
              %11 = air.wait_all async [%async_token_2]  {id = 5 : i32}
              scf.yield %11 : !air.async.token
            }
            %9 = air.token.release async [%8]  %arg7
            scf.yield %9 : !air.async.token
          } else {
            %7 = air.token.acquire async  %arg7
            %8 = air.wait_all async [%7]  {id = 2 : i32}
            %9 = scf.for %arg8 = %c0 to %c16 step %c1_1 iter_args(%arg9 = %8) -> (!air.async.token) {
              %async_token_5, %v = air.execute [%arg9] -> (i32) {
                %r = memref.load %arg6[%arg8] : memref<16xi32, strided<[1]>, 2 : i32>
                air.execute_terminator %r : i32
              } {id = 4 : i32}
              %12 = air.wait_all async [%async_token_5]  {id = 7 : i32}
              scf.yield %12 : !air.async.token
            }
            scf.yield %9 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%4] {
          memref.dealloc %results : memref<32xi32, 2 : i32>
        } {id = 4 : i32}
      }
    }
    return
  }
}

// -----

// The herd takes a token it never uses, and no core takes the buffer: nothing
// to place, and the token goes away.
// CHECK-LABEL: aie.device
// CHECK-NOT: _token0
// CHECK-NOT: air.token
// CHECK: airrt.segment_metadata
module {
  func.func @unused_token() {
    %0 = air.launch async () in () attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg7=%3) : !air.token attributes {id = 1 : i32} {
          %5 = air.wait_all async  {id = 1 : i32}
        }
        %async_token_0 = air.execute [%4] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
    }
    return
  }
}

// -----

// @rewrite_after in a loop that carries the write's token: the next trip's
// acquire of "empty" does not protect this trip's write after the release.
module {
  air.channel @yout []
  func.func @rewrite_after_loop(%arg0: memref<16xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @seg async  attributes {id = 2 : i32} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %alloc : memref<16xi32, 2 : i32>
        } {id = 1 : i32}
        %3 = air.token.alloc %results : memref<16xi32, 2 : i32>
        %4 = air.token.alloc %results init(1) : memref<16xi32, 2 : i32>
        %5 = air.herd @h async [%async_token]  tile (%arg2, %arg3) in (%arg4=%c1, %arg5=%c2) args(%arg6=%results, %arg7=%3, %arg8=%4) : memref<16xi32, 2 : i32>, !air.token, !air.token attributes {id = 1 : i32} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c5_i32 = arith.constant 5 : i32
          %6 = arith.cmpi eq, %arg3, %c0 : index
          %7 = scf.if %6 -> (!air.async.token) {
            %w = air.wait_all async  {id = 9 : i32}
            %l = scf.for %t = %c0 to %c4 step %c1_1 iter_args(%dep = %w) -> (!air.async.token) {
              %8 = air.token.acquire async [%dep]  %arg8
              %async_token_2 = air.execute [%8] {
                memref.store %c5_i32, %arg6[%c0] : memref<16xi32, 2 : i32>
              } {id = 2 : i32}
              %10 = air.token.release async [%async_token_2]  %arg7
              %11 = air.token.acquire async [%10]  %arg7
              // expected-error@+1 {{becomes a DMA transfer of a buffer with counting tokens, which the core does not wait for}}
              %12 = air.channel.put async [%11]  @yout[] (%arg6[] [] []) {id = 1 : i32} : (memref<16xi32, 2 : i32>)
              %13 = air.token.release async [%12]  %arg8
              // expected-note@+1 {{this access}}
              %async_token_3 = air.execute [%13] {
                memref.store %c5_i32, %arg6[%c0] : memref<16xi32, 2 : i32>
              } {id = 3 : i32}
              scf.yield %async_token_3 : !air.async.token
            }
            scf.yield %l : !air.async.token
          } else {
            %8 = air.wait_all async  {id = 8 : i32}
            scf.yield %8 : !air.async.token
          }
        }
        %async_token_0 = air.execute [%5] {
          memref.dealloc %results : memref<16xi32, 2 : i32>
        } {id = 4 : i32}
      }
      %2 = air.channel.get async  @yout[] (%arg1[] [] []) {id = 2 : i32} : (memref<16xi32>)
    }
    return
  }
}
