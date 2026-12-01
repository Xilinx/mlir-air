//===- access_through_view.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -split-input-file | FileCheck %s

// A write through a view of a buffer is a write of the buffer. The loop writes
// %a row by row through memref.subview; the put that sends the whole buffer
// after it must wait for the loop, as it would if the loop wrote %a directly.

// CHECK-LABEL: func.func @f
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: air.channel.put async [%[[LOOP]]]  @out
module {
  air.channel @out [1, 1]
  func.func @f(%arg0: memref<64x64xbf16>) {
    %c1 = arith.constant 1 : index
    air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c64 = arith.constant 64 : index
      %cst = arith.constant 2.000000e+00 : bf16
      %v = vector.broadcast %cst : bf16 to vector<16xbf16>
      %v2 = vector.broadcast %cst : bf16 to vector<1x16xbf16>
      %a = memref.alloc() : memref<64x64xbf16, 2>
      scf.for %i = %c0 to %c64 step %c1_0 {
        scf.for %j = %c0 to %c64 step %c16 {
          %s = memref.subview %a[%i, %j] [1, 16] [1, 1] : memref<64x64xbf16, 2> to memref<1x16xbf16, strided<[64, 1], offset: ?>, 2>
          vector.transfer_write %v2, %s[%c0, %c0] {in_bounds = [true, true]} : vector<1x16xbf16>, memref<1x16xbf16, strided<[64, 1], offset: ?>, 2>
        }
      }
      air.channel.put @out[%tx, %ty] (%a[] [] []) : (memref<64x64xbf16, 2>)
      memref.dealloc %a : memref<64x64xbf16, 2>
    }
    return
  }
}

// -----

// The same through memref.cast, which air-dependency wraps in an air.execute:
// the writes reach the buffer through the execute's result.

// CHECK-LABEL: func.func @f
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: air.channel.put async [%[[LOOP]]]  @out
module {
  air.channel @out [1, 1]
  func.func @f() {
    %c1 = arith.constant 1 : index
    air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %v = arith.constant 7 : i32
      %a = memref.alloc() : memref<64xi32, 2>
      %d = memref.cast %a : memref<64xi32, 2> to memref<?xi32, 2>
      scf.for %i = %c0 to %c64 step %c1_0 {
        memref.store %v, %d[%i] : memref<?xi32, 2>
      }
      air.channel.put @out[%tx, %ty] (%a[] [] []) : (memref<64xi32, 2>)
      memref.dealloc %a : memref<64xi32, 2>
    }
    return
  }
}
