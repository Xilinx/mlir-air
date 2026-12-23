//===- nested_loop_task_queue.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-to-aie="row-offset=2 col-offset=0 device=npu2 use-lock-race-condition-fix-auto=true" | FileCheck %s

// (A x4, B) repeated a trip at a time (nested_loop_task_order.mlir) on a
// target whose DMA task queue holds 4 tasks, all queued when the device is
// configured. Two trips take 4 tasks:

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK-COUNT-4: aie.dma_start(MM2S, 0
// CHECK-NOT: aie.dma_start(MM2S, 0

air.channel @ca [1, 1]
func.func @nest_two_trips(%arg0: memref<4096xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<4096xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.get async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<4096xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 2 : index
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

// Three trips would take 6, more than the queue holds: an error, not a
// program with tasks that would be dropped.

air.channel @ca [1, 1]
func.func @nest_three_trips(%arg0: memref<4096xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<4096xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.get async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<4096xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      // expected-error @+1 {{failed to generate dma bd program}}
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
            // expected-error @+1 {{is moved in a loop nest whose trips each run several DMA tasks on its channel, in order; that takes more than the 4 tasks the channel can hold}}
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
