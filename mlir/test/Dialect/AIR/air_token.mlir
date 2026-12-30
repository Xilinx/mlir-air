//===- air_token.mlir ------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics | FileCheck %s
// RUN: air-opt %s -split-input-file -verify-diagnostics -mlir-print-op-generic | air-opt -split-input-file | FileCheck %s

// Two cores hand a buffer allocated outside the herd to each other (D90):
// tokens bound to the buffer, acquired and released sync and async.
// CHECK-LABEL: func.func @handoff
// CHECK: %[[FULL:.*]] = air.token.alloc %[[BUF:.*]] : memref<16xi32, 2 : i32>
// CHECK: %[[EMPTY:.*]] = air.token.alloc %[[BUF]] init(1) : memref<16xi32, 2 : i32>
// CHECK: air.herd {{.*}} args({{.*}}=%[[BUF]], %[[F:.*]]=%[[FULL]], %[[E:.*]]=%[[EMPTY]]) : memref<16xi32, 2 : i32>, !air.token, !air.token
// CHECK: air.token.acquire %{{.*}}{{$}}
// CHECK: air.token.release %{{.*}}{{$}}
// CHECK: %[[A:.*]] = air.token.acquire async [%{{.*}}] %{{.*}} amount(2)
// CHECK: air.token.release async [%[[A]]] %{{.*}} amount(2)
func.func private @produce(memref<16xi32, 2 : i32>)
func.func private @consume(memref<16xi32, 2 : i32>)
func.func @handoff() {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  air.segment @s {
    %s1 = arith.constant 1 : index
    %s2 = arith.constant 2 : index
    %buf = memref.alloc() : memref<16xi32, 2 : i32>
    %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
    %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
    air.herd tile (%x, %y) in (%sx = %s1, %sy = %s2) args(%b = %buf, %f = %full, %e = %empty) : memref<16xi32, 2 : i32>, !air.token, !air.token {
      air.token.acquire %e
      func.call @produce(%b) : (memref<16xi32, 2 : i32>) -> ()
      air.token.release %f
      %t = air.wait_all async
      %a = air.token.acquire async [%t] %f amount(2)
      %r = air.token.release async [%a] %e amount(2)
    }
    memref.dealloc %buf : memref<16xi32, 2 : i32>
  }
  return
}

// -----

func.func @negative_init() {
  %buf = memref.alloc() : memref<16xi32, 2 : i32>
  // expected-error@+1 {{'air.token.alloc' op starts at -1; a count is not negative}}
  %t = air.token.alloc %buf init(-1) : memref<16xi32, 2 : i32>
  return
}

// -----

func.func @zero_acquire() {
  %buf = memref.alloc() : memref<16xi32, 2 : i32>
  %t = air.token.alloc %buf : memref<16xi32, 2 : i32>
  // expected-error@+1 {{'air.token.acquire' op takes 0; the amount is at least 1}}
  air.token.acquire %t amount(0)
  return
}

// -----

func.func @zero_release() {
  %buf = memref.alloc() : memref<16xi32, 2 : i32>
  %t = air.token.alloc %buf : memref<16xi32, 2 : i32>
  // expected-error@+1 {{'air.token.release' op adds 0; the amount is at least 1}}
  air.token.release %t amount(0)
  return
}
