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
func.func @copy_blocks(%src: memref<4xi32>, %dst: memref<4xi32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  air.herd @workers tile (%x, %y) in (%nx=%c2, %ny=%c1)
      args(%a=%src, %b=%dst) : memref<4xi32>, memref<4xi32> {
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
    vector.transfer_write %out, %stage[%c0] {in_bounds = [true]} : vector<2xi32>, memref<2xi32, 2>
    air.dma_memcpy_nd (%b[%off] [2] [1], %stage[] [] []) : (memref<4xi32>, memref<2xi32, 2>)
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
func.func @copy_blocks_async(%src: memref<4xi32>, %dst: memref<4xi32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.herd @workers async tile (%x, %y) in (%nx=%c2, %ny=%c1)
      args(%a=%src, %b=%dst) : memref<4xi32>, memref<4xi32> {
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
      vector.transfer_write %out, %stage[%c0] {in_bounds = [true]} : vector<2xi32>, memref<2xi32, 2>
    }
    %t9 = air.dma_memcpy_nd async [%t6] (%b[%off] [2] [1], %stage[] [] []) : (memref<4xi32>, memref<2xi32, 2>)
    %t7 = air.execute [%t5] {
      memref.dealloc %tmp : memref<4xi32, 2>
    }
    %t8 = air.execute [%t9] {
      memref.dealloc %stage : memref<2xi32, 2>
    }
  }
  return
}

// -----

// An offset in an air.execute that stays non-constant once the tile index is
// 0 (x * 2 + i over a loop): the execute's body is copied out of it, so the
// shrunk buffer's accesses read a value that needs no token, and the transfer
// keeps the original. The copy folds to the loop index.

// CHECK-LABEL: func.func @loop_offset_async
// CHECK: scf.for %[[I:[a-z0-9_]+]] =
// CHECK: %{{.*}}, %[[OFF:.*]] = air.execute
// CHECK-NOT: air.execute {{.*}}-> (index)
// CHECK: air.dma_memcpy_nd async {{.*}}, %{{.*}}[%[[OFF]]] [1] [1])
// CHECK: vector.transfer_write %{{.*}}, %{{.*}}[%[[I]]] {{.*}} memref<2xi32, 2>
func.func @loop_offset_async(%src: memref<4xi32>, %dst: memref<4xi32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.herd @workers async tile (%x, %y) in (%nx=%c2, %ny=%c1)
      args(%a=%src, %b=%dst) : memref<4xi32>, memref<4xi32> {
    %c0 = arith.constant 0 : index
    %c1_0 = arith.constant 1 : index
    %step = arith.constant 2 : index
    %pad = arith.constant 0 : i32
    %t1, %stage = air.execute -> (memref<1xi32, 2>) {
      %alloc = memref.alloc() : memref<1xi32, 2>
      air.execute_terminator %alloc : memref<1xi32, 2>
    }
    %t2, %tmp = air.execute -> (memref<4xi32, 2>) {
      %alloc = memref.alloc() : memref<4xi32, 2>
      air.execute_terminator %alloc : memref<4xi32, 2>
    }
    %w = air.wait_all async [%t1, %t2]
    %1 = scf.for %i = %c0 to %step step %c1_0 iter_args(%dep = %w) -> (!air.async.token) {
      %t0, %off = air.execute [%dep] -> (index) {
        %m = arith.muli %x, %step : index
        %s = arith.addi %m, %i : index
        air.execute_terminator %s : index
      }
      %2 = air.dma_memcpy_nd async [%t0] (%stage[] [] [], %a[%off] [1] [1]) : (memref<1xi32, 2>, memref<4xi32>)
      %t3, %data = air.execute [%2] -> (vector<1xi32>) {
        %v = vector.transfer_read %stage[%c0], %pad {in_bounds = [true]} : memref<1xi32, 2>, vector<1xi32>
        air.execute_terminator %v : vector<1xi32>
      }
      %t4 = air.execute [%t3] {
        vector.transfer_write %data, %tmp[%off] {in_bounds = [true]} : vector<1xi32>, memref<4xi32, 2>
      }
      %t5, %back = air.execute [%t4] -> (vector<1xi32>) {
        %v = vector.transfer_read %tmp[%off], %pad {in_bounds = [true]} : memref<4xi32, 2>, vector<1xi32>
        air.execute_terminator %v : vector<1xi32>
      }
      %t6 = air.execute [%t5] {
        vector.transfer_write %back, %stage[%c0] {in_bounds = [true]} : vector<1xi32>, memref<1xi32, 2>
      }
      %t9 = air.dma_memcpy_nd async [%t6] (%b[%off] [1] [1], %stage[] [] []) : (memref<4xi32>, memref<1xi32, 2>)
      scf.yield %t9 : !air.async.token
    }
    %t7 = air.execute [%1] {
      memref.dealloc %tmp : memref<4xi32, 2>
    }
    %t8 = air.execute [%1] {
      memref.dealloc %stage : memref<1xi32, 2>
    }
  }
  return
}
