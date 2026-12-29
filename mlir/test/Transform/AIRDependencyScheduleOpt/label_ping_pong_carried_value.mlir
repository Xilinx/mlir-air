//===- label_ping_pong_carried_value.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-label-scf-for-to-ping-pong | FileCheck %s

// A loop filling a buffer each trip and carrying an offset besides its token
// (stepped each trip, as a K loop's block pointers are): the ping-pong
// transform takes loops carrying tokens only, so it is not labeled. The same
// loop carrying its token only is.

// CHECK-LABEL: func.func @carries_offset
// CHECK:       scf.for
// CHECK-NOT:   hoist_alloc
// CHECK-NOT:   } {unroll
// CHECK:       return

// CHECK-LABEL: func.func @carries_token
// CHECK:       memref.alloc() {hoist_alloc = true} : memref<32x32xbf16, 2>
// CHECK:       } {unroll = 2 : i32}

module {
  air.channel @load_chan [1]
  func.func @carries_offset(%arg0: memref<256x1024xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg4) in (%arg6=%c1) {
      %1 = air.segment async {
        %c1_0 = arith.constant 1 : index
        %2 = air.herd @herd_0 async tile (%arg21, %arg22) in (%arg23=%c1_0, %arg24=%c1_0) {
          %c0 = arith.constant 0 : index
          %c32 = arith.constant 32 : index
          %c64 = arith.constant 64 : index
          %c512 = arith.constant 512 : index
          %async_token_0 = air.wait_all async
          %3:2 = scf.for %arg10 = %c0 to %c512 step %c64 iter_args(%off = %c0, %arg11 = %async_token_0) -> (index, !air.async.token) {
            %async_token_a, %results_a = air.execute [%arg11] -> (memref<32x32xbf16, 2>) {
              %alloc_a = memref.alloc() : memref<32x32xbf16, 2>
              air.execute_terminator %alloc_a : memref<32x32xbf16, 2>
            }
            %fill = air.channel.get async [%async_token_a] @load_chan[] (%results_a[] [] []) : (memref<32x32xbf16, 2>)
            %async_token_d = air.execute [%fill] {
              memref.dealloc %results_a : memref<32x32xbf16, 2>
            }
            %next = arith.addi %off, %c32 : index
            scf.yield %next, %async_token_d : index, !air.async.token
          }
        }
      }
    }
    return
  }

  func.func @carries_token(%arg0: memref<256x1024xbf16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg4) in (%arg6=%c1) {
      %1 = air.segment async {
        %c1_0 = arith.constant 1 : index
        %2 = air.herd @herd_1 async tile (%arg21, %arg22) in (%arg23=%c1_0, %arg24=%c1_0) {
          %c0 = arith.constant 0 : index
          %c64 = arith.constant 64 : index
          %c512 = arith.constant 512 : index
          %async_token_0 = air.wait_all async
          %3 = scf.for %arg10 = %c0 to %c512 step %c64 iter_args(%arg11 = %async_token_0) -> (!air.async.token) {
            %async_token_a, %results_a = air.execute [%arg11] -> (memref<32x32xbf16, 2>) {
              %alloc_a = memref.alloc() : memref<32x32xbf16, 2>
              air.execute_terminator %alloc_a : memref<32x32xbf16, 2>
            }
            %fill = air.channel.get async [%async_token_a] @load_chan[] (%results_a[] [] []) : (memref<32x32xbf16, 2>)
            %async_token_d = air.execute [%fill] {
              memref.dealloc %results_a : memref<32x32xbf16, 2>
            }
            scf.yield %async_token_d : !air.async.token
          }
        }
      }
    }
    return
  }
}
