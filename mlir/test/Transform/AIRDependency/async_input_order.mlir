//===- async_input_order.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// Ops async in the input are ordered only by the tokens the input gives them:
// the pass adds no dependency between two of them. An op the pass makes async
// is ordered against them in program order, both ways.

// Two async copies over one buffer: no dependency between them. The copy
// written without async, after them, waits for both; the async copy after it
// waits for it.

// CHECK-LABEL: func.func @conflicts
// CHECK: %[[A:.*]] = air.execute {
// CHECK-NEXT: memref.copy %arg0, %arg1
// CHECK: %[[B:.*]] = air.execute {
// CHECK-NEXT: memref.copy %arg0, %arg1
// CHECK: %[[S:.*]] = air.execute [%[[A]], %[[B]]] {
// CHECK-NEXT: memref.copy %arg1, %arg2
// CHECK: air.execute [%[[S]]] {
// CHECK-NEXT: memref.copy %arg2, %arg0
func.func @conflicts(%a: memref<16xi32>, %b: memref<16xi32>, %c: memref<16xi32>) {
  %t0 = air.execute {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  %t1 = air.execute {
    memref.copy %a, %b : memref<16xi32> to memref<16xi32>
  }
  memref.copy %b, %c : memref<16xi32> to memref<16xi32>
  %t2 = air.execute {
    memref.copy %c, %a : memref<16xi32> to memref<16xi32>
  }
  return
}

// The result of an async air.execute, used by an async op without a token
// from it, and by an op written without async: only the latter waits for it.

// CHECK-LABEL: func.func @results
// CHECK: %[[L:.*]], %[[V:.*]] = air.execute -> (i32) {
// CHECK: air.execute {
// CHECK-NEXT: memref.store %[[V]], %arg1
// CHECK: air.execute [%[[L]]] {
// CHECK-NEXT: memref.store %[[V]], %arg2
func.func @results(%a: memref<4xi32>, %b: memref<4xi32>, %c: memref<4xi32>) {
  %c0 = arith.constant 0 : index
  %t, %v = air.execute -> (i32) {
    %x = memref.load %a[%c0] : memref<4xi32>
    air.execute_terminator %x : i32
  }
  %u = air.execute {
    memref.store %v, %b[%c0] : memref<4xi32>
  }
  memref.store %v, %c[%c0] : memref<4xi32>
  return
}

// A loop holding an async copy into %a and a copy into %b written without
// async: the async read of %a after the loop does not wait for the loop, the
// async read of %b does.

// CHECK-LABEL: func.func @mixed_loop
// CHECK: %[[L:.*]] = scf.for
// CHECK: scf.yield
// CHECK: air.execute {
// CHECK-NEXT: memref.copy %arg0, %arg2
// CHECK: air.execute [%[[L]]] {
// CHECK-NEXT: memref.copy %arg1, %arg3
func.func @mixed_loop(%a: memref<16xi32>, %b: memref<16xi32>, %x: memref<16xi32>, %y: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    %t = air.execute {
      memref.copy %x, %a : memref<16xi32> to memref<16xi32>
    }
    memref.copy %y, %b : memref<16xi32> to memref<16xi32>
  }
  %ra = air.execute {
    memref.copy %a, %x : memref<16xi32> to memref<16xi32>
  }
  %rb = air.execute {
    memref.copy %b, %y : memref<16xi32> to memref<16xi32>
  }
  return
}

// The same across iterations: the async read of %a, which an earlier
// iteration's async copy writes, gets no carried token; the async read of %b,
// which an earlier iteration's copy written without async writes, gets it.

// CHECK-LABEL: func.func @mixed_carried
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: air.execute {
// CHECK-NEXT: memref.copy %arg0, %arg2
// CHECK: air.execute [%[[T]]] {
// CHECK-NEXT: memref.copy %arg1, %arg3
func.func @mixed_carried(%a: memref<16xi32>, %b: memref<16xi32>, %c: memref<16xi32>, %d: memref<16xi32>, %x: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    %ra = air.execute {
      memref.copy %a, %c : memref<16xi32> to memref<16xi32>
    }
    %rb = air.execute {
      memref.copy %b, %d : memref<16xi32> to memref<16xi32>
    }
    %wa = air.execute [%ra] {
      memref.copy %x, %a : memref<16xi32> to memref<16xi32>
    }
    memref.copy %x, %b : memref<16xi32> to memref<16xi32>
  }
  return
}
