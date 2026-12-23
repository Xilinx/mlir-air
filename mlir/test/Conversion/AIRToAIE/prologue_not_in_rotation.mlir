//===- prologue_not_in_rotation.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="emit-while-loop=true row-offset=2 col-offset=0 device=npu3 use-lock-race-condition-fix-auto=true" --split-input-file | FileCheck %s

// A core gets W once, then X0 and X1 in turn in a loop of 3 trips that reads
// W, on one channel, all of one type. W is not in the X0 / X1 rotation (a
// peeled first fill the loop does not read would be, as in
// air_channel_peeled_rotation.mlir). The channel's circular chain (the core
// reruns its body each dispatch) is W, then X0, X1 three times, then W again.
// Taken for a 3-buffer rotation, the chain was W, X0, X1, W: after X1 it waited
// for W, which the core holds for good, a deadlock on the first dispatch.

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(S2MM, 0, ^[[W:bb[0-9]+]],
// CHECK: ^[[W]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[WB:buf[0-9]+]] :
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK-COUNT-6: aie.dma_bd(%{{buf[0-9]+}} : memref<256xi32, 2 : i32> offset = 0 len = 256) {task_id = 0 : i32}
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[W]]

air.channel @ca [1, 1]
func.func @prologue(%arg0: memref<1024xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<1024xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<1024xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %t0, %w = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t1, %x0 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t2, %x1 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %g = air.channel.get async [%t0] @ca[%tx, %ty] (%w[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
        %r = scf.for %i = %c0_1 to %c3 step %c1_1 iter_args(%d = %g) -> (!air.async.token) {
          %p0 = air.channel.get async [%d, %t1] @ca[%tx, %ty] (%x0[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %p1 = air.channel.get async [%p0, %t2] @ca[%tx, %ty] (%x1[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
          // (the loop reads W: W stays resident)
          %u = air.execute [%p1] {
            %v = memref.load %w[%c0_1] : memref<256xi32, 2 : i32>
            memref.store %v, %x1[%c0_1] : memref<256xi32, 2 : i32>
          }
          scf.yield %u : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// The memtile side: W2 filled and sent once, then X0 and X1 filled and sent in
// turn in a loop of 3 trips, all of one type. Nothing fills W2 in the loop, so
// it is not in the X0 / X1 rotation, on either channel: W2's transfer is a task
// of its own, then the loop's. (Taken for a rotation, the send chain W2, X0, X1
// waits for W2 again after X1, and the receive chain writes the second X0 into
// W2.)

// CHECK-LABEL: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^[[W:bb[0-9]+]], ^[[L:bb[0-9]+]])
// CHECK: ^[[W]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[WB:buf[0-9]+]] :
// CHECK: ^[[L]]:
// CHECK-NEXT: aie.dma_start(MM2S, 0, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}, repeat_count = 2)
// CHECK-NOT: aie.dma_bd(%[[WB]] :
// CHECK: aie.dma_start(S2MM, 0, ^[[RW:bb[0-9]+]], ^[[RL:bb[0-9]+]])
// CHECK: ^[[RW]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[WB]] :
// CHECK: ^[[RL]]:
// CHECK-NEXT: aie.dma_start(S2MM, 0, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}, repeat_count = 2)
// CHECK-NOT: aie.dma_bd(%[[WB]] :

air.channel @wi [1]
air.channel @ca [1, 1]
func.func @memtile_prologue(%arg0: memref<1024xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<1024xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @wi[%c0] (%o[] [] []) {id = 1 : i32} : (memref<1024xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c3_s = arith.constant 3 : index
      %t0, %w2 = air.execute -> (memref<256xi32, 1 : i32>) {
        %x = memref.alloc() : memref<256xi32, 1 : i32>
        air.execute_terminator %x : memref<256xi32, 1 : i32>
      }
      %t1, %x0 = air.execute -> (memref<256xi32, 1 : i32>) {
        %x = memref.alloc() : memref<256xi32, 1 : i32>
        air.execute_terminator %x : memref<256xi32, 1 : i32>
      }
      %t2, %x1 = air.execute -> (memref<256xi32, 1 : i32>) {
        %x = memref.alloc() : memref<256xi32, 1 : i32>
        air.execute_terminator %x : memref<256xi32, 1 : i32>
      }
      %g = air.channel.get async [%t0] @wi[%c0_s] (%w2[] [] []) {id = 2 : i32} : (memref<256xi32, 1 : i32>)
      %p = air.channel.put async [%g] @ca[%c0_s, %c0_s] (%w2[] [] []) {id = 3 : i32} : (memref<256xi32, 1 : i32>)
      %r = scf.for %i = %c0_s to %c3_s step %c1_s iter_args(%d = %p) -> (!air.async.token) {
        %g0 = air.channel.get async [%d, %t1] @wi[%c0_s] (%x0[] [] []) {id = 4 : i32} : (memref<256xi32, 1 : i32>)
        %p0 = air.channel.put async [%g0] @ca[%c0_s, %c0_s] (%x0[] [] []) {id = 5 : i32} : (memref<256xi32, 1 : i32>)
        %g1 = air.channel.get async [%p0, %t2] @wi[%c0_s] (%x1[] [] []) {id = 6 : i32} : (memref<256xi32, 1 : i32>)
        %p1 = air.channel.put async [%g1] @ca[%c0_s, %c0_s] (%x1[] [] []) {id = 7 : i32} : (memref<256xi32, 1 : i32>)
        scf.yield %p1 : !air.async.token
      }
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) attributes {id = 8 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c7 = arith.constant 7 : index
        %t3, %b = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %q = scf.for %i = %c0_1 to %c7 step %c1_1 iter_args(%d = %t3) -> (!air.async.token) {
          %h = air.channel.get async [%d] @ca[%tx, %ty] (%b[] [] []) {id = 9 : i32} : (memref<256xi32, 2 : i32>)
          scf.yield %h : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// As the first case, but the loop reads W through a view made before it.

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(S2MM, 0, ^[[W:bb[0-9]+]],
// CHECK: ^[[W]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[WB:buf[0-9]+]] :
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK-COUNT-6: aie.dma_bd(%{{buf[0-9]+}} : memref<256xi32, 2 : i32> offset = 0 len = 256) {task_id = 0 : i32}
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[W]]

air.channel @ca [1, 1]
func.func @prologue_view(%arg0: memref<1024xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<1024xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<1024xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %t0, %w = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t1, %x0 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t2, %x1 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %g = air.channel.get async [%t0] @ca[%tx, %ty] (%w[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
        %wv = memref.subview %w[0] [128] [1] : memref<256xi32, 2 : i32> to memref<128xi32, strided<[1]>, 2 : i32>
        %r = scf.for %i = %c0_1 to %c3 step %c1_1 iter_args(%d = %g) -> (!air.async.token) {
          %p0 = air.channel.get async [%d, %t1] @ca[%tx, %ty] (%x0[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %p1 = air.channel.get async [%p0, %t2] @ca[%tx, %ty] (%x1[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
          // (the loop reads W: W stays resident)
          %u = air.execute [%p1] {
            %v = memref.load %wv[%c0_1] : memref<128xi32, strided<[1]>, 2 : i32>
            memref.store %v, %x1[%c0_1] : memref<256xi32, 2 : i32>
          }
          scf.yield %u : !air.async.token
        }
      }
    }
  }
  return
}


// -----

// A core sends W, then X0, X1, W in a loop of 3 trips, then X0, X1: W is moved
// inside the loop too, so the three buffers are one rotation, a circular chain
// of three BDs.

// CHECK-LABEL: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(MM2S, 0, ^[[R0:bb[0-9]+]],
// CHECK: ^[[R0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{buf[0-9]+}} :
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[R1:bb[0-9]+]]
// CHECK: ^[[R1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{buf[0-9]+}} :
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[R2:bb[0-9]+]]
// CHECK: ^[[R2]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{buf[0-9]+}} :
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[R0]]

air.channel @ca [1, 1]
func.func @rotation_sent(%arg0: memref<1024xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) args(%o=%arg0) : memref<1024xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.get async @ca[%c0, %c0] (%o[] [] []) {id = 1 : i32} : (memref<1024xi32>)
    %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %t0, %w = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t1, %x0 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %t2, %x1 = air.execute -> (memref<256xi32, 2 : i32>) {
          %x = memref.alloc() : memref<256xi32, 2 : i32>
          air.execute_terminator %x : memref<256xi32, 2 : i32>
        }
        %g = air.channel.put async [%t0] @ca[%tx, %ty] (%w[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
        %r = scf.for %i = %c0_1 to %c3 step %c1_1 iter_args(%d = %g) -> (!air.async.token) {
          %p0 = air.channel.put async [%d, %t1] @ca[%tx, %ty] (%x0[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %p1 = air.channel.put async [%p0, %t2] @ca[%tx, %ty] (%x1[] [] []) {id = 6 : i32} : (memref<256xi32, 2 : i32>)
          %p2 = air.channel.put async [%p1] @ca[%tx, %ty] (%w[] [] []) {id = 7 : i32} : (memref<256xi32, 2 : i32>)
          scf.yield %p2 : !air.async.token
        }
        %e0 = air.channel.put async [%r] @ca[%tx, %ty] (%x0[] [] []) {id = 8 : i32} : (memref<256xi32, 2 : i32>)
        %e1 = air.channel.put async [%e0] @ca[%tx, %ty] (%x1[] [] []) {id = 9 : i32} : (memref<256xi32, 2 : i32>)
      }
    }
  }
  return
}

