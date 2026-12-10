//===- air_split_l2_memref_two_funcs.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// Two funcs, each with an L2 buffer to split. The pass adds a channel to the
// module for each, so it splits the funcs one after another: each new channel
// gets its own name, @a's first.
// CHECK: air.channel @channel_0 [2, 1]
// CHECK: air.channel @channel_1 [4, 1]
// CHECK-NOT: air.channel @channel_
// CHECK-LABEL: func.func @a
// CHECK-COUNT-2: air.channel.get {{.*}} @channel_0[
// CHECK-NOT: @channel_1
// CHECK-LABEL: func.func @b
// CHECK-COUNT-4: air.channel.get {{.*}} @channel_1[
// CHECK-NOT: @channel_0

module {
  air.channel @inA [1]
  air.channel @inB [1]
  air.channel @aL2ToL1 [1, 2]
  air.channel @bL2ToL1 [1, 4]
  func.func @a(%arg0: memref<5120xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2) in (%arg3=%c1) args(%arg4=%arg0) : memref<5120xbf16> attributes {id = 1 : i32} {
      %1 = air.segment @segment_a async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %async_token, %results = air.execute -> (memref<5120xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<5120xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<5120xbf16, 1 : i32>
        }
        %2 = air.channel.get async [%async_token]  @inA[%c0] (%results[] [] []) {id = 1 : i32} : (memref<5120xbf16, 1 : i32>)
        %3 = air.channel.put async [%2]  @aL2ToL1[%c0, %c0] (%results[0] [2560] [1]) {id = 2 : i32} : (memref<5120xbf16, 1 : i32>)
        %4 = air.channel.put async [%2]  @aL2ToL1[%c0, %c1_0] (%results[2560] [2560] [1]) {id = 3 : i32} : (memref<5120xbf16, 1 : i32>)
        %async_token_0 = air.execute [%3, %4] {
          memref.dealloc %results : memref<5120xbf16, 1 : i32>
        }
        %5 = air.herd @herd_a async tile (%arg6, %arg7) in (%arg8=%c1_0, %arg9=%c2) attributes {id = 2 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token_3, %results_3 = air.execute -> (memref<2560xbf16, 2 : i32>) {
            %alloc = memref.alloc() : memref<2560xbf16, 2 : i32>
            air.execute_terminator %alloc : memref<2560xbf16, 2 : i32>
          }
          %6 = air.channel.get async [%async_token_3]  @aL2ToL1[%arg6, %arg7] (%results_3[] [] []) {id = 4 : i32} : (memref<2560xbf16, 2 : i32>)
          %async_token_4 = air.execute [%6] {
            memref.dealloc %results_3 : memref<2560xbf16, 2 : i32>
          }
        }
      }
    }
    return
  }
  func.func @b(%arg0: memref<12288xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2) in (%arg3=%c1) args(%arg4=%arg0) : memref<12288xbf16> attributes {id = 1 : i32} {
      %1 = air.segment @segment_b async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %async_token_1, %results_1 = air.execute -> (memref<12288xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<12288xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<12288xbf16, 1 : i32>
        }
        %5 = air.channel.get async [%async_token_1]  @inB[%c0] (%results_1[] [] []) {id = 1 : i32} : (memref<12288xbf16, 1 : i32>)
        %6 = air.channel.put async [%5]  @bL2ToL1[%c0, %c0] (%results_1[0] [3072] [1]) {id = 2 : i32} : (memref<12288xbf16, 1 : i32>)
        %7 = air.channel.put async [%5]  @bL2ToL1[%c0, %c1_0] (%results_1[3072] [3072] [1]) {id = 3 : i32} : (memref<12288xbf16, 1 : i32>)
        %8 = air.channel.put async [%5]  @bL2ToL1[%c0, %c2] (%results_1[6144] [3072] [1]) {id = 4 : i32} : (memref<12288xbf16, 1 : i32>)
        %9 = air.channel.put async [%5]  @bL2ToL1[%c0, %c3] (%results_1[9216] [3072] [1]) {id = 5 : i32} : (memref<12288xbf16, 1 : i32>)
        %async_token_2 = air.execute [%6, %7, %8, %9] {
          memref.dealloc %results_1 : memref<12288xbf16, 1 : i32>
        }
        %12 = air.herd @herd_b async tile (%arg6, %arg7) in (%arg8=%c1_0, %arg9=%c4) attributes {id = 2 : i32, x_loc = 0 : i64, y_loc = 4 : i64} {
          %async_token_5, %results_5 = air.execute -> (memref<3072xbf16, 2 : i32>) {
            %alloc = memref.alloc() : memref<3072xbf16, 2 : i32>
            air.execute_terminator %alloc : memref<3072xbf16, 2 : i32>
          }
          %13 = air.channel.get async [%async_token_5]  @bL2ToL1[%arg6, %arg7] (%results_5[] [] []) {id = 6 : i32} : (memref<3072xbf16, 2 : i32>)
          %async_token_6 = air.execute [%13] {
            memref.dealloc %results_5 : memref<3072xbf16, 2 : i32>
          }
        }
      }
    }
    return
  }
}
