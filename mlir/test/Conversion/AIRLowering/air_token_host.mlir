//===- air_token_host.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std | FileCheck %s

// Counting tokens (D90) are the cores' locks (air-to-aie): the host's copy of
// the herd drops its acquires, releases and token operands, and the tokens
// go; the segment and the herd lower as without them.
// CHECK-LABEL: func.func @tok
// CHECK-NOT: air.token
// CHECK-NOT: air.segment @
// CHECK: airrt.herd_load "h" () {segment_name = "seg"}
// CHECK-NOT: air.token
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

