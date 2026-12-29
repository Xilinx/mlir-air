//===- air_defer_host_loop_waits.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-defer-host-loop-waits -split-input-file %s | FileCheck %s

// Each trip feeds its rows of A and drains its rows of C. The trips do not
// touch each other's data, so a trip's transfers stop waiting for the previous
// trip's; the trip waits for those instead, and the loop's last trip is waited
// on right after the loop.

// CHECK-LABEL: func.func @window
// CHECK:       %[[R:.*]] = scf.for %[[I:.*]] = {{.*}} iter_args(%[[PREV:.*]] = %{{.*}}) -> (!air.async.token) {
// CHECK:         %[[P:.*]] = air.channel.put async @In[]
// CHECK:         %[[G:.*]] = air.channel.get async @Out[]
// CHECK:         %[[J:.*]] = air.wait_all async [%[[P]], %[[G]]]
// CHECK:         air.wait_all [%[[PREV]]] {air.prev_trip_wait}
// CHECK:         scf.yield %[[J]]
// CHECK:       air.wait_all [%[[R]]]
// CHECK:       %[[DONE:.*]] = air.wait_all async
// CHECK:       air.wait_all [%[[DONE]]]
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @window(%A: memref<64x64xi32>, %C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%a = %A, %c = %C, %nn = %n) : memref<64x64xi32>, memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %p = air.channel.put async [%t] @In[] (%a[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// The loop reads back what it writes: its trips are left in order.

// CHECK-LABEL: func.func @reads_written
// CHECK:       air.channel.put async [%{{.*}}] @In[]
// CHECK-NOT:   air.prev_trip_wait
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @reads_written(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %p = air.channel.put async [%t] @In[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Every trip writes the same rows of C: its trips are left in order.

// CHECK-LABEL: func.func @same_rows
// CHECK:       air.channel.get async [%{{.*}}] @Out[]
// CHECK-NOT:   air.prev_trip_wait
module {
  air.channel @Out [1]
  func.func @same_rows(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %g = air.channel.get async [%t] @Out[] (%c[%c0, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}
