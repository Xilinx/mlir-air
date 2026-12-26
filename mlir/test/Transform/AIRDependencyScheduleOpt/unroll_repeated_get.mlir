//===- unroll_repeated_get.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A core receives three rounds into one buffer and keeps none of them (they
// are padding): the core takes each round, so all three gets remain, not one.

// CHECK-LABEL: @repeated_get
// CHECK:       air.herd
// CHECK-COUNT-3: air.channel.get async {{.*}} @chan_rounds
// CHECK-NOT:   air.channel.get async {{.*}} @chan_rounds

module {
  air.channel @chan_rounds [1]
  func.func @repeated_get(%arg0: memref<1536xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<1536xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c3 = arith.constant 3 : index
      %p = air.channel.put async @chan_rounds[] (%a[%c0, %c0] [%c3, %c512] [%c512, %c1]) {id = 1 : i32} : (memref<1536xbf16>)
      %1 = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %2 = air.herd @core async tile (%tx, %ty) in (%sx = %c1_s, %sy = %c1_s) {
          %c0_0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c3_0 = arith.constant 3 : index
          %t0, %buf = air.execute -> (memref<512xbf16, 2 : i32>) {
            %alloc = memref.alloc() : memref<512xbf16, 2 : i32>
            air.execute_terminator %alloc : memref<512xbf16, 2 : i32>
          }
          %t = scf.for %iv = %c0_0 to %c3_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
            %g = air.channel.get async [%arg] @chan_rounds[] (%buf[] [] []) {id = 2 : i32} : (memref<512xbf16, 2 : i32>)
            scf.yield %g : !air.async.token
          }
          %t1 = air.execute [%t] {
            memref.dealloc %buf : memref<512xbf16, 2 : i32>
          }
        }
      }
    }
    return
  }
}

// -----

// A memtile's DMA repeats its descriptor however many rounds arrive, so the
// same loop at L2 still folds into one get, which keeps the count of rounds it
// receives as its air.refeed_count.

// CHECK-LABEL: @repeated_get_l2
// CHECK:       air.segment
// CHECK-NOT:   scf.for
// CHECK:       air.channel.get async {{.*}} @chan_rounds_l2{{.*}}air.refeed_count = 3
// CHECK-NOT:   air.channel.get async {{.*}} @chan_rounds_l2

module {
  air.channel @chan_rounds_l2 [1]
  func.func @repeated_get_l2(%arg0: memref<1536xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<1536xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c3 = arith.constant 3 : index
      %p = air.channel.put async @chan_rounds_l2[] (%a[%c0, %c0] [%c3, %c512] [%c512, %c1]) {id = 1 : i32} : (memref<1536xbf16>)
      %1 = air.segment @seg async {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c3_0 = arith.constant 3 : index
        %t0, %buf = air.execute -> (memref<512xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<512xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<512xbf16, 1 : i32>
        }
        %t = scf.for %iv = %c0_0 to %c3_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %g = air.channel.get async [%arg] @chan_rounds_l2[] (%buf[] [] []) {id = 2 : i32} : (memref<512xbf16, 1 : i32>)
          scf.yield %g : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<512xbf16, 1 : i32>
        }
      }
    }
    return
  }
}
