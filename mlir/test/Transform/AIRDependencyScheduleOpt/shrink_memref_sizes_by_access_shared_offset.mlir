//===- shrink_memref_sizes_by_access_shared_offset.mlir -------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-shrink-memref-sizes-by-access -split-input-file | FileCheck %s

// An offset that a shrunk buffer shares with the transfer of a buffer that
// does not shrink. The shrunk buffer's accesses take a copy of the offset with
// the herd's tile index at 0; the transfer keeps the offset (#2887).

// CHECK-LABEL: func.func @copy_blocks
// CHECK: %[[OFF:.*]] = arith.muli %{{.*}}, %{{.*}} : index
// CHECK: memref.alloc() {air.shrinkage = true} : memref<2xi32, 2>
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[%[[OFF]]] [2] [1])
// CHECK: vector.transfer_write %{{.*}}, %{{.*}}[%c0] {{.*}} memref<2xi32, 2>
// CHECK: vector.transfer_read %{{.*}}[%c0], {{.*}} memref<2xi32, 2>
func.func @copy_blocks(%src: memref<4xi32>, %dst: memref<2x2xi32, 2>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  air.herd @workers tile (%x, %y) in (%nx=%c2, %ny=%c1)
      args(%a=%src, %b=%dst) : memref<4xi32>, memref<2x2xi32, 2> {
    %c0 = arith.constant 0 : index
    %step = arith.constant 2 : index
    %pad = arith.constant 0 : i32
    %off = arith.muli %x, %step : index
    %stage = memref.alloc() : memref<2xi32, 2>
    %tmp = memref.alloc() : memref<4xi32, 2>
    air.dma_memcpy_nd (%stage[] [] [], %a[%off] [2] [1]) : (memref<2xi32, 2>, memref<4xi32>)
    %data = vector.transfer_read %stage[%c0], %pad {in_bounds = [true]} : memref<2xi32, 2>, vector<2xi32>
    vector.transfer_write %data, %tmp[%off] {in_bounds = [true]} : vector<2xi32>, memref<4xi32, 2>
    %out = vector.transfer_read %tmp[%off], %pad {in_bounds = [true]} : memref<4xi32, 2>, vector<2xi32>
    vector.transfer_write %out, %b[%x, %c0] {in_bounds = [true]} : vector<2xi32>, memref<2x2xi32, 2>
    memref.dealloc %tmp : memref<4xi32, 2>
    memref.dealloc %stage : memref<2xi32, 2>
  }
  return
}

// -----

// The same, with the offset computed in an air.execute (async form): the
// execute is copied for the shrunk buffer, and the transfer keeps the original.

// CHECK-LABEL: func.func @copy_blocks_async
// CHECK: %{{.*}}, %[[OFF:.*]] = air.execute -> (index) {
// CHECK-NEXT: arith.muli
// CHECK: air.dma_memcpy_nd async {{.*}}, %{{.*}}[%[[OFF]]] [2] [1])
// CHECK-NOT: [%[[OFF]]] {in_bounds
func.func @copy_blocks_async(%src: memref<4xi32>, %dst: memref<2x2xi32, 2>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.herd @workers async tile (%x, %y) in (%nx=%c2, %ny=%c1)
      args(%a=%src, %b=%dst) : memref<4xi32>, memref<2x2xi32, 2> {
    %c0 = arith.constant 0 : index
    %step = arith.constant 2 : index
    %pad = arith.constant 0 : i32
    %t0, %off = air.execute -> (index) {
      %m = arith.muli %x, %step : index
      air.execute_terminator %m : index
    }
    %t1, %stage = air.execute -> (memref<2xi32, 2>) {
      %alloc = memref.alloc() : memref<2xi32, 2>
      air.execute_terminator %alloc : memref<2xi32, 2>
    }
    %t2, %tmp = air.execute -> (memref<4xi32, 2>) {
      %alloc = memref.alloc() : memref<4xi32, 2>
      air.execute_terminator %alloc : memref<4xi32, 2>
    }
    %1 = air.dma_memcpy_nd async [%t0, %t1] (%stage[] [] [], %a[%off] [2] [1]) : (memref<2xi32, 2>, memref<4xi32>)
    %t3, %data = air.execute [%1] -> (vector<2xi32>) {
      %v = vector.transfer_read %stage[%c0], %pad {in_bounds = [true]} : memref<2xi32, 2>, vector<2xi32>
      air.execute_terminator %v : vector<2xi32>
    }
    %t4 = air.execute [%t2, %t3] {
      vector.transfer_write %data, %tmp[%off] {in_bounds = [true]} : vector<2xi32>, memref<4xi32, 2>
    }
    %t5, %out = air.execute [%t4] -> (vector<2xi32>) {
      %v = vector.transfer_read %tmp[%off], %pad {in_bounds = [true]} : memref<4xi32, 2>, vector<2xi32>
      air.execute_terminator %v : vector<2xi32>
    }
    %t6 = air.execute [%t5] {
      vector.transfer_write %out, %b[%x, %c0] {in_bounds = [true]} : vector<2xi32>, memref<2x2xi32, 2>
    }
    %t7 = air.execute [%t5] {
      memref.dealloc %tmp : memref<4xi32, 2>
    }
    %t8 = air.execute [%t3] {
      memref.dealloc %stage : memref<2xi32, 2>
    }
  }
  return
}
