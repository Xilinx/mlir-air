//===- refeed_equal_trip_siblings.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu3" -air-to-aie="row-offset=2 col-offset=0 device=npu3 use-lock-race-condition-fix-auto=true" | FileCheck %s

// A memtile buffer counted 4 sends a fill, sent by two loops of 2 trips in a
// row on one channel: its first half twice, then its second half twice, to a
// core that takes all four in one loop. The memtile sends A, A, B, B, not one
// chain of A and B taken in turn.

// CHECK-LABEL: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<128xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.dma_start(MM2S, 0,
// CHECK-NOT: offset = 0 len = 64
// CHECK: aie.dma_bd(%{{.*}} : memref<128xi32, 1 : i32> offset = 64 len = 64)
// CHECK-NOT: offset = 0 len = 64
// CHECK: aie.dma_bd(%{{.*}} : memref<128xi32, 1 : i32> offset = 64 len = 64)
// CHECK: aie.dma_start(S2MM

module {
  air.channel @cin [1]
  air.channel @cout [1, 1]
  func.func @equal_trip_siblings(%arg0: memref<128xi32>, %arg1: memref<256xi32>) {
    %0 = air.launch async () in () args(%a = %arg0, %o = %arg1) : memref<128xi32>, memref<256xi32> {
      %p = air.channel.put async @cin[] (%a[] [] []) {id = 1 : i32} : (memref<128xi32>)
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c4 = arith.constant 4 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<128xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<128xi32, 1 : i32>
          air.execute_terminator %alloc : memref<128xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @cin[] (%buf[] [] []) {id = 2 : i32} : (memref<128xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @cout[%c0, %c0] (%buf[%c0] [%c64] [%c1]) {id = 3 : i32} : (memref<128xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %tb = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @cout[%c0, %c0] (%buf[%c64] [%c64] [%c1]) {id = 4 : i32} : (memref<128xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx = %c1, %sy = %c1) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %t1, %l = air.execute -> (memref<64xi32, 2 : i32>) {
            %al = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %al : memref<64xi32, 2 : i32>
          }
          %r = scf.for %j = %k0 to %k4 step %k1 iter_args(%d = %t1) -> (!air.async.token) {
            %gg = air.channel.get async [%d] @cout[%tx, %ty] (%l[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %gg : !air.async.token
          }
        }
        %t2 = air.execute [%tb, %h] {
          memref.dealloc %buf : memref<128xi32, 1 : i32>
        }
      }
    }
    return
  }
}
