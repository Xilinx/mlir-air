//===- dma_to_channel_hoist_loop_token.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dma-to-channel | FileCheck %s

// The loop's token is waited on only inside the cases of a switch, so a trip
// may take a case that does not wait on it. Each hoisted loop's yield waits
// on the token itself as well as on the switch.

// CHECK-LABEL: func.func @switch_in_loop
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[S:.*]] = scf.index_switch
// CHECK: air.wait_all async [%[[T]], %[[S]]]
// CHECK: scf.for {{.*}} iter_args(%[[T2:.*]] = %{{.*}})
// CHECK: %[[S2:.*]] = scf.index_switch
// CHECK: air.wait_all async [%[[T2]], %[[S2]]]

module {
  air.channel @chan [1, 1]
  func.func @switch_in_loop(%arg0: memref<4x16xi32>, %arg1: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<4x16xi32>, memref<4x16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @segl async  args(%arg8=%arg6, %arg9=%arg7) : memref<4x16xi32>, memref<4x16xi32> attributes {id = 2 : i32} {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c4 = arith.constant 4 : index
        %c16 = arith.constant 16 : index
        %c0_i32 = arith.constant 0 : i32
        %c1_i32 = arith.constant 1 : i32
        %2 = air.wait_all async  {id = 4 : i32}
        %3 = scf.for %arg10 = %c0 to %c4 step %c1_0 iter_args(%arg11 = %2) -> (!air.async.token) {
          %c2_1 = arith.constant 2 : index
          %c1_i32_2 = arith.constant 1 : i32
          %c0_i32_3 = arith.constant 0 : i32
          %c0_4 = arith.constant 0 : index
          %c1_5 = arith.constant 1 : index
          %c16_6 = arith.constant 16 : index
          %5 = arith.cmpi sge, %arg10, %c2_1 : index
          %6 = arith.select %5, %c1_i32_2, %c0_i32_3 : i32
          %7 = arith.index_cast %6 : i32 to index
          %8 = air.wait_all async [%arg11]  {id = 1 : i32}
          %9 = scf.index_switch %7 -> !air.async.token 
          case 0 {
            %11 = air.channel.get async [%arg11]  @chan[] (%arg8[%arg10, %c0_4] [%c1_5, %c16_6] [%c16_6, %c1_5]) {id = 2 : i32} : (memref<4x16xi32>)
            %12 = air.wait_all async [%11]  {id = 3 : i32}
            scf.yield %12 : !air.async.token
          }
          default {
            %11 = arith.subi %arg10, %c2_1 : index
            %12 = air.channel.get async [%arg11]  @chan[] (%arg9[%11, %c0_4] [%c1_5, %c16_6] [%c16_6, %c1_5]) {id = 1 : i32} : (memref<4x16xi32>)
            %13 = air.wait_all async [%12]  {id = 2 : i32}
            scf.yield %13 : !air.async.token
          }
          %10 = air.wait_all async [%8, %9]  {id = 5 : i32}
          scf.yield %10 : !air.async.token
        }
        %4 = air.herd @hl async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 1 : i32} {
          %c0_1 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c4_3 = arith.constant 4 : index
          %5 = air.wait_all async  {id = 6 : i32}
          %6 = scf.for %arg14 = %c0_1 to %c4_3 step %c1_2 iter_args(%arg15 = %5) -> (!air.async.token) {
            %async_token, %results = air.execute -> (memref<16xi32, 2>) {
              %alloc = memref.alloc() : memref<16xi32, 2>
              air.execute_terminator %alloc : memref<16xi32, 2>
            } {id = 1 : i32}
            %7 = air.channel.put async [%arg15, %async_token]  @chan[] (%results[] [] []) {id = 3 : i32} : (memref<16xi32, 2>)
            %async_token_4 = air.execute [%7] {
              memref.dealloc %results : memref<16xi32, 2>
            } {id = 2 : i32}
            %8 = air.wait_all async [%7]  {id = 7 : i32}
            scf.yield %8 : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The same, with the loop's token reaching the cases through a wait_all in
// the loop body.

// CHECK-LABEL: func.func @switch_in_loop_through_wait_all
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[S:.*]] = scf.index_switch
// CHECK: air.wait_all async [%[[T]], %[[S]]]

module {
  air.channel @chan2 [1, 1]
  func.func @switch_in_loop_through_wait_all(%arg0: memref<4x16xi32>, %arg1: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<4x16xi32>, memref<4x16xi32> attributes {id = 3 : i32} {
      %1 = air.segment @segl async  args(%arg8=%arg6, %arg9=%arg7) : memref<4x16xi32>, memref<4x16xi32> attributes {id = 2 : i32} {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c4 = arith.constant 4 : index
        %c16 = arith.constant 16 : index
        %c0_i32 = arith.constant 0 : i32
        %c1_i32 = arith.constant 1 : i32
        %2 = air.wait_all async  {id = 4 : i32}
        %3 = scf.for %arg10 = %c0 to %c4 step %c1_0 iter_args(%arg11 = %2) -> (!air.async.token) {
          %c2_1 = arith.constant 2 : index
          %c1_i32_2 = arith.constant 1 : i32
          %c0_i32_3 = arith.constant 0 : i32
          %c0_4 = arith.constant 0 : index
          %c1_5 = arith.constant 1 : index
          %c16_6 = arith.constant 16 : index
          %5 = arith.cmpi sge, %arg10, %c2_1 : index
          %6 = arith.select %5, %c1_i32_2, %c0_i32_3 : i32
          %7 = arith.index_cast %6 : i32 to index
          %8 = air.wait_all async [%arg11]  {id = 1 : i32}
          %w = air.wait_all async [%arg11]
          %9 = scf.index_switch %7 -> !air.async.token 
          case 0 {
            %11 = air.channel.get async [%w]  @chan2[] (%arg8[%arg10, %c0_4] [%c1_5, %c16_6] [%c16_6, %c1_5]) {id = 2 : i32} : (memref<4x16xi32>)
            %12 = air.wait_all async [%11]  {id = 3 : i32}
            scf.yield %12 : !air.async.token
          }
          default {
            %11 = arith.subi %arg10, %c2_1 : index
            %12 = air.channel.get async [%w]  @chan2[] (%arg9[%11, %c0_4] [%c1_5, %c16_6] [%c16_6, %c1_5]) {id = 1 : i32} : (memref<4x16xi32>)
            %13 = air.wait_all async [%12]  {id = 2 : i32}
            scf.yield %13 : !air.async.token
          }
          %10 = air.wait_all async [%8, %9]  {id = 5 : i32}
          scf.yield %10 : !air.async.token
        }
        %4 = air.herd @hl async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 1 : i32} {
          %c0_1 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c4_3 = arith.constant 4 : index
          %5 = air.wait_all async  {id = 6 : i32}
          %6 = scf.for %arg14 = %c0_1 to %c4_3 step %c1_2 iter_args(%arg15 = %5) -> (!air.async.token) {
            %async_token, %results = air.execute -> (memref<16xi32, 2>) {
              %alloc = memref.alloc() : memref<16xi32, 2>
              air.execute_terminator %alloc : memref<16xi32, 2>
            } {id = 1 : i32}
            %7 = air.channel.put async [%arg15, %async_token]  @chan2[] (%results[] [] []) {id = 3 : i32} : (memref<16xi32, 2>)
            %async_token_4 = air.execute [%7] {
              memref.dealloc %results : memref<16xi32, 2>
            } {id = 2 : i32}
            %8 = air.wait_all async [%7]  {id = 7 : i32}
            scf.yield %8 : !air.async.token
          }
        }
      }
    }
    return
  }
}

