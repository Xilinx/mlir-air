//===- opt_memtile_dma_bds_core_wraps.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A core fills 6 of the 8 blocks of each row of its L1 tile. Blocks 6 x 8 x 8
// run on in memory, 384 elements, wider than a core tile BD's wrap (255): the
// list folds to wraps a core BD takes. The memtile's side keeps its 1023.

// CHECK-LABEL: func.func @partial_tile
// CHECK: air.channel.put {{.*}} @l1[] (%{{.*}}[%c0{{.*}}, %c0{{.*}}] [%c8{{.*}}, %c384{{.*}}] [%c512{{.*}}, %c1{{.*}}]) : (memref<8x8x8x8xbf16, 1>)
// CHECK: air.channel.get {{.*}} @l1[%{{.*}}, %{{.*}}] (%{{.*}}[%c0{{.*}}, %c0{{.*}}, %c0{{.*}}] [%c8{{.*}}, %c6{{.*}}, %c64{{.*}}] [%c512{{.*}}, %c64{{.*}}, %c1{{.*}}]) : (memref<8x8x8x8xbf16, 2>)

module {
  air.channel @l1 [1, 1]
  func.func @partial_tile() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t, %buf = air.execute -> (memref<8x8x8x8xbf16, 1>) {
          %a = memref.alloc() : memref<8x8x8x8xbf16, 1>
          air.execute_terminator %a : memref<8x8x8x8xbf16, 1>
        }
        %p = air.channel.put async [%t] @l1[] (%buf[0, 0, 0, 0] [8, 6, 8, 8] [512, 64, 8, 1]) : (memref<8x8x8x8xbf16, 1>)
        %2 = air.herd @herd async tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %t1, %l1buf = air.execute -> (memref<8x8x8x8xbf16, 2>) {
            %a1 = memref.alloc() : memref<8x8x8x8xbf16, 2>
            air.execute_terminator %a1 : memref<8x8x8x8xbf16, 2>
          }
          %g = air.channel.get async [%t1] @l1[%x, %y] (%l1buf[0, 0, 0, 0] [8, 6, 8, 8] [512, 64, 8, 1]) : (memref<8x8x8x8xbf16, 2>)
          %t2 = air.execute [%g] {
            memref.dealloc %l1buf : memref<8x8x8x8xbf16, 2>
          }
        }
        %3 = air.execute [%p, %2] {
          memref.dealloc %buf : memref<8x8x8x8xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// A core's 257 elements, every other one: 257 is prime, so no split fits the
// core's 255 without a factor of 1. The list is left as it is (for the BD's
// verifier to report), not split into itself and 1 over and over.

// CHECK-LABEL: func.func @prime_extent
// CHECK: air.channel.get {{.*}} @l1[%{{.*}}, %{{.*}}] (%{{.*}}[0] [257] [2]) : (memref<514xbf16, 2>)

module {
  air.channel @l1 [1, 1]
  func.func @prime_extent() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t, %buf = air.execute -> (memref<514xbf16, 1>) {
          %a = memref.alloc() : memref<514xbf16, 1>
          air.execute_terminator %a : memref<514xbf16, 1>
        }
        %p = air.channel.put async [%t] @l1[] (%buf[0] [257] [2]) : (memref<514xbf16, 1>)
        %2 = air.herd @herd async tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %t1, %l1buf = air.execute -> (memref<514xbf16, 2>) {
            %a1 = memref.alloc() : memref<514xbf16, 2>
            air.execute_terminator %a1 : memref<514xbf16, 2>
          }
          %g = air.channel.get async [%t1] @l1[%x, %y] (%l1buf[0] [257] [2]) : (memref<514xbf16, 2>)
          %t2 = air.execute [%g] {
            memref.dealloc %l1buf : memref<514xbf16, 2>
          }
        }
        %3 = air.execute [%p, %2] {
          memref.dealloc %buf : memref<514xbf16, 1>
        }
      }
    }
    return
  }
}
