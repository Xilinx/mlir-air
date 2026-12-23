//===- refeed_sent_once_a_trip.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu3 use-lock-race-condition-fix-auto=true" | FileCheck %s

// A re-fed memtile buffer x (air.refeed_count = 3) filled once and sent once
// on each trip of a 3-trip loop, after q, which is filled and sent on every
// trip, on the same MM2S channel. The flow wants (q x)^3, so the channel's
// circular chain is one BD each, the chain's passes being the trips; not q
// once and x three times in a row, which waits for x's second send while the
// core waits for the second q.

// CHECK-LABEL: aie.device
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^[[B0:bb[0-9]+]],
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[Q:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[X:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

air.channel @cx [1]
air.channel @cq [1]
air.channel @tc [1, 1]
func.func @sent_once_a_trip(%arg0: memref<64xi32>, %arg1: memref<192xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%x=%arg0, %q=%arg1) : memref<64xi32>, memref<192xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @cx[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
    %2 = air.channel.put async @cq[%c0] (%q[] [] []) {id = 2 : i32} : (memref<192xi32>)
    %7 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c0_1 = arith.constant 0 : index
      %t0, %xb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split, air.refeed_count = 3 : i32} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %t1, %qb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %8 = air.channel.get async [%t0] @cx[%c0_1] (%xb[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
      %11 = scf.for %i = %c0_1 to %c3 step %c1_0 iter_args(%a = %8) -> (!air.async.token) {
        %9 = air.channel.get async [%a, %t1] @cq[%c0_1] (%qb[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %10 = air.channel.put async [%9] @tc[%c0_1, %c0_1] (%qb[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %12 = air.channel.put async [%10] @tc[%c0_1, %c0_1] (%xb[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        scf.yield %12 : !air.async.token
      }
      %13 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c1_2 = arith.constant 1 : index
        %c3_2 = arith.constant 3 : index
        %c0_2 = arith.constant 0 : index
        %t2, %l1 = air.execute -> (memref<128xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<128xi32, 2 : i32>
          air.execute_terminator %alloc : memref<128xi32, 2 : i32>
        }
        %14 = scf.for %j = %c0_2 to %c3_2 step %c1_2 iter_args(%b = %t2) -> (!air.async.token) {
          %15 = air.channel.get async [%b] @tc[%tx, %ty] (%l1[0] [64] [1]) {id = 7 : i32} : (memref<128xi32, 2 : i32>)
          %16 = air.channel.get async [%15] @tc[%tx, %ty] (%l1[64] [64] [1]) {id = 8 : i32} : (memref<128xi32, 2 : i32>)
          scf.yield %16 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// The same in two nested loops (2 x 3 trips, air.refeed_count = 6): x is
// still sent once a trip of the inner loop, after q.

// CHECK-LABEL: aie.device
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^[[B0:bb[0-9]+]],
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[Q:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[X:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

air.channel @cx [1]
air.channel @cq [1]
air.channel @tc [1, 1]
func.func @sent_once_a_trip_nested(%arg0: memref<64xi32>, %arg1: memref<384xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%x=%arg0, %q=%arg1) : memref<64xi32>, memref<384xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @cx[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
    %2 = air.channel.put async @cq[%c0] (%q[] [] []) {id = 2 : i32} : (memref<384xi32>)
    %7 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c0_1 = arith.constant 0 : index
      %t0, %xb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split, air.refeed_count = 6 : i32} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %t1, %qb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %8 = air.channel.get async [%t0] @cx[%c0_1] (%xb[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
      %c2 = arith.constant 2 : index
      %11 = scf.for %o = %c0_1 to %c2 step %c1_0 iter_args(%ao = %8) -> (!air.async.token) {
        %20 = scf.for %i = %c0_1 to %c3 step %c1_0 iter_args(%a = %ao) -> (!air.async.token) {
          %9 = air.channel.get async [%a, %t1] @cq[%c0_1] (%qb[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %10 = air.channel.put async [%9] @tc[%c0_1, %c0_1] (%qb[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %12 = air.channel.put async [%10] @tc[%c0_1, %c0_1] (%xb[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %12 : !air.async.token
        }
        scf.yield %20 : !air.async.token
      }
      %13 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c1_2 = arith.constant 1 : index
        %c3_2 = arith.constant 6 : index
        %c0_2 = arith.constant 0 : index
        %t2, %l1 = air.execute -> (memref<128xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<128xi32, 2 : i32>
          air.execute_terminator %alloc : memref<128xi32, 2 : i32>
        }
        %14 = scf.for %j = %c0_2 to %c3_2 step %c1_2 iter_args(%b = %t2) -> (!air.async.token) {
          %15 = air.channel.get async [%b] @tc[%tx, %ty] (%l1[0] [64] [1]) {id = 7 : i32} : (memref<128xi32, 2 : i32>)
          %16 = air.channel.get async [%15] @tc[%tx, %ty] (%l1[64] [64] [1]) {id = 8 : i32} : (memref<128xi32, 2 : i32>)
          scf.yield %16 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// x sent through a view of it: still once a trip.

// CHECK-LABEL: aie.device
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^[[B0:bb[0-9]+]],
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[Q:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[X:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

air.channel @cx [1]
air.channel @cq [1]
air.channel @tc [1, 1]
func.func @sent_once_a_trip_view(%arg0: memref<64xi32>, %arg1: memref<192xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%x=%arg0, %q=%arg1) : memref<64xi32>, memref<192xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @cx[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
    %2 = air.channel.put async @cq[%c0] (%q[] [] []) {id = 2 : i32} : (memref<192xi32>)
    %7 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c0_1 = arith.constant 0 : index
      %t0, %xb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split, air.refeed_count = 3 : i32} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %t1, %qb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %8 = air.channel.get async [%t0] @cx[%c0_1] (%xb[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
      %11 = scf.for %i = %c0_1 to %c3 step %c1_0 iter_args(%a = %8) -> (!air.async.token) {
        %9 = air.channel.get async [%a, %t1] @cq[%c0_1] (%qb[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %10 = air.channel.put async [%9] @tc[%c0_1, %c0_1] (%qb[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %v = memref.subview %xb[0] [64] [1] : memref<64xi32, 1 : i32> to memref<64xi32, strided<[1]>, 1 : i32>
        %12 = air.channel.put async [%10] @tc[%c0_1, %c0_1] (%v[] [] []) {id = 6 : i32} : (memref<64xi32, strided<[1]>, 1 : i32>)
        scf.yield %12 : !air.async.token
      }
      %13 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c1_2 = arith.constant 1 : index
        %c3_2 = arith.constant 3 : index
        %c0_2 = arith.constant 0 : index
        %t2, %l1 = air.execute -> (memref<128xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<128xi32, 2 : i32>
          air.execute_terminator %alloc : memref<128xi32, 2 : i32>
        }
        %14 = scf.for %j = %c0_2 to %c3_2 step %c1_2 iter_args(%b = %t2) -> (!air.async.token) {
          %15 = air.channel.get async [%b] @tc[%tx, %ty] (%l1[0] [64] [1]) {id = 7 : i32} : (memref<128xi32, 2 : i32>)
          %16 = air.channel.get async [%15] @tc[%tx, %ty] (%l1[64] [64] [1]) {id = 8 : i32} : (memref<128xi32, 2 : i32>)
          scf.yield %16 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// x filled three times in a loop beside the one that sends it (its count set
// to 3 here): the count is not the send loop's trips per fill, so the chain
// keeps x three times in a row.

// CHECK-LABEL: aie.device
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0,
// CHECK-COUNT-3: aie.dma_bd(%[[X:buf[0-9]+]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.dma_start(S2MM

air.channel @cx [1]
air.channel @cq [1]
air.channel @tc [1, 1]
func.func @filled_in_sibling_loop(%arg0: memref<192xi32>, %arg1: memref<192xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%x=%arg0, %q=%arg1) : memref<192xi32>, memref<192xi32> {
    %c0 = arith.constant 0 : index
    %1 = air.channel.put async @cx[%c0] (%x[] [] []) {id = 1 : i32} : (memref<192xi32>)
    %2 = air.channel.put async @cq[%c0] (%q[] [] []) {id = 2 : i32} : (memref<192xi32>)
    %7 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
      %c1_0 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c0_1 = arith.constant 0 : index
      %t0, %xb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split, air.refeed_count = 3 : i32} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %t1, %qb = air.execute -> (memref<64xi32, 1 : i32>) {
        %alloc = memref.alloc() {air.memtile_col = 0 : i32, air.no_split} : memref<64xi32, 1 : i32>
        air.execute_terminator %alloc : memref<64xi32, 1 : i32>
      }
      %8 = scf.for %f = %c0_1 to %c3 step %c1_0 iter_args(%af = %t0) -> (!air.async.token) {
        %g = air.channel.get async [%af] @cx[%c0_1] (%xb[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        scf.yield %g : !air.async.token
      }
      %11 = scf.for %i = %c0_1 to %c3 step %c1_0 iter_args(%a = %8) -> (!air.async.token) {
        %9 = air.channel.get async [%a, %t1] @cq[%c0_1] (%qb[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %10 = air.channel.put async [%9] @tc[%c0_1, %c0_1] (%qb[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %12 = air.channel.put async [%10] @tc[%c0_1, %c0_1] (%xb[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        scf.yield %12 : !air.async.token
      }
      %13 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        %c1_2 = arith.constant 1 : index
        %c3_2 = arith.constant 3 : index
        %c0_2 = arith.constant 0 : index
        %t2, %l1 = air.execute -> (memref<128xi32, 2 : i32>) {
          %alloc = memref.alloc() : memref<128xi32, 2 : i32>
          air.execute_terminator %alloc : memref<128xi32, 2 : i32>
        }
        %14 = scf.for %j = %c0_2 to %c3_2 step %c1_2 iter_args(%b = %t2) -> (!air.async.token) {
          %15 = air.channel.get async [%b] @tc[%tx, %ty] (%l1[0] [64] [1]) {id = 7 : i32} : (memref<128xi32, 2 : i32>)
          %16 = air.channel.get async [%15] @tc[%tx, %ty] (%l1[64] [64] [1]) {id = 8 : i32} : (memref<128xi32, 2 : i32>)
          scf.yield %16 : !air.async.token
        }
      }
    }
  }
  return
}
