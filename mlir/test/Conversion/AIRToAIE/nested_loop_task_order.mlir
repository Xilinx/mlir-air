//===- nested_loop_task_order.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu3 use-lock-race-condition-fix-auto=true" | FileCheck %s

// A core puts A four times in an inner loop, then B, three times over: the
// channel sends (A x4, B) x3. Each transfer's count must not take the outer
// loop's trips, which would send A x12 and then B x3.

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[A:buf[0-9]+]] :
// CHECK: aie.dma_start(MM2S, 0, ^{{[a-z0-9]+}}, ^{{[a-z0-9]+}})
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[B:buf[0-9]+]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 3)
// CHECK: aie.dma_bd(%[[A]] :
// CHECK: aie.dma_start(MM2S, 0, ^{{[a-z0-9]+}}, ^{{[a-z0-9]+}})
// CHECK: aie.dma_bd(%[[B]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 3)
// CHECK: aie.dma_bd(%[[A]] :
// CHECK: aie.dma_start(MM2S, 0, ^{{[a-z0-9]+}}, ^{{[a-z0-9]+}})
// CHECK: aie.dma_bd(%[[B]] :
// CHECK-NOT: aie.dma_start(MM2S, 0

air.channel @ca [1, 1]
func.func @nest(%arg0: memref<4096xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<4096xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.get async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<4096xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %t0, %a = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t1, %b = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %r = scf.for %i = %c0_1 to %c3 step %c1_1 iter_args(%d = %t0) -> (!air.async.token) {
          %r2 = scf.for %j = %c0_1 to %c4 step %c1_1 iter_args(%e = %d) -> (!air.async.token) {
            %p = air.channel.put async [%e] @ca[%tx, %ty] (%a[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
            scf.yield %p : !air.async.token
          }
          %q = air.channel.put async [%r2, %t1] @ca[%tx, %ty] (%b[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          scf.yield %q : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// B in a loop of its own too: (A x4, B x2) x3, not A x12 then B x6.

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 3)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[A:buf[0-9]+]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 1)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[B:buf[0-9]+]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 3)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[A]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 1)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[B]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 3)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[A]] :
// CHECK: aie.dma_start(MM2S, 0, {{.*}}repeat_count = 1)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[B]] :
// CHECK-NOT: aie.dma_start(MM2S, 0

air.channel @ca [1, 1]
func.func @nest_two_loops(%arg0: memref<4096xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<4096xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.get async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<4096xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %t0, %a = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t1, %b = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %r = scf.for %i = %c0_1 to %c3 step %c1_1 iter_args(%d = %t0) -> (!air.async.token) {
          %r2 = scf.for %j = %c0_1 to %c4 step %c1_1 iter_args(%e = %d) -> (!air.async.token) {
            %p = air.channel.put async [%e] @ca[%tx, %ty] (%a[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
            scf.yield %p : !air.async.token
          }
          %c2 = arith.constant 2 : index
          %r3 = scf.for %k = %c0_1 to %c2 step %c1_1 iter_args(%f = %r2) -> (!air.async.token) {
            %q = air.channel.put async [%f, %t1] @ca[%tx, %ty] (%b[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
            scf.yield %q : !air.async.token
          }
          scf.yield %r3 : !air.async.token
        }
      }
    }
  }
  return
}

