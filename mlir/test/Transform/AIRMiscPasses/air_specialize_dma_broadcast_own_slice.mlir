//===- air_specialize_dma_broadcast_own_slice.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-specialize-dma-broadcast -split-input-file -mlir-print-local-scope | FileCheck %s

// A row broadcast into the cores' own slices of a buffer partitioned by tile
// index. Each row's copy keeps the tile ids in its destination: they select
// the receiving core's slice, and the buffer's per-core shrink can reset them
// to 0 only while they are tile ids.

// CHECK-LABEL: func.func @own_slice
// CHECK: air.herd {{.*}} tile (%[[TX:.*]], %[[TY:.*]]) in
// CHECK: affine.if
// CHECK: air.dma_memcpy_nd async (%{{.*}}[%[[TX]], %[[TY]], %{{.*}}] {{.*}}broadcast_set = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 1 >= 0)>
// CHECK: air.dma_memcpy_nd async (%{{.*}}[%[[TX]], %[[TY]], %{{.*}}] {{.*}}broadcast_set = affine_set<()[s0, s1] : (s0 - 1 == 0, s1 >= 0, -s1 + 1 >= 0)>

#set = affine_set<(d0, d1)[s0] : (d0 - s0 == 0, d1 >= 0, -d1 + 1 >= 0, s0 >= 0, -s0 + 1 >= 0)>
func.func @own_slice(%l2: memref<32x16xbf16, 1>, %l1: memref<2x2x16xbf16, 2>) {
  %c2 = arith.constant 2 : index
  %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2, %b=%l1) : memref<32x16xbf16, 1>, memref<2x2x16xbf16, 2> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %t, %row = air.execute -> (index) {
      %r = arith.muli %tx, %c16 : index
      air.execute_terminator %r : index
    }
    %d = air.dma_memcpy_nd async [%t] (%b[%tx, %ty, %c0] [%c1, %c1, %c16] [%c32, %c16, %c1], %h2[%row, %c0] [%c1, %c16] [%c16, %c1]) {broadcast_pattern = #set} : (memref<2x2x16xbf16, 2>, memref<32x16xbf16, 1>)
  }
  return
}

// -----

// The same copy into a buffer allocated in the herd: its offsets are places in
// each core's own buffer, not the slice of a partitioned one, and each row's
// copy gets its row's constant there.

// CHECK-LABEL: func.func @buffer_in_herd
// CHECK: affine.if
// CHECK: air.dma_memcpy_nd async {{.*}}(%{{.*}}[%c0{{.*}}, %{{.*}}, %{{.*}}] {{.*}}broadcast_set = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 1 >= 0)>
// CHECK: air.dma_memcpy_nd async {{.*}}(%{{.*}}[%c1{{.*}}, %{{.*}}, %{{.*}}] {{.*}}broadcast_set = affine_set<()[s0, s1] : (s0 - 1 == 0, s1 >= 0, -s1 + 1 >= 0)>

#set1 = affine_set<(d0, d1)[s0] : (d0 - s0 == 0, d1 >= 0, -d1 + 1 >= 0, s0 >= 0, -s0 + 1 >= 0)>
func.func @buffer_in_herd(%l2: memref<2x16xbf16, 1>) {
  %c2 = arith.constant 2 : index
  %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c2, %sy=%c2) args(%h2=%l2) : memref<2x16xbf16, 1> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %ta, %b = air.execute -> (memref<2x2x16xbf16, 2>) {
      %a = memref.alloc() : memref<2x2x16xbf16, 2>
      air.execute_terminator %a : memref<2x2x16xbf16, 2>
    }
    %d = air.dma_memcpy_nd async [%ta] (%b[%tx, %ty, %c0] [%c1, %c1, %c16] [%c32, %c16, %c1], %h2[%tx, %c0] [%c1, %c16] [%c16, %c1]) {broadcast_pattern = #set1} : (memref<2x2x16xbf16, 2>, memref<2x16xbf16, 1>)
  }
  return
}
