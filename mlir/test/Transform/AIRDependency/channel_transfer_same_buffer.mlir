//===- channel_transfer_same_buffer.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -split-input-file | FileCheck %s

// A put and a get that move data to each other, through one buffer. Once both
// are async, a token edge between them deadlocks: the get waits for the put to
// finish, and the put for the get to take its data.

// Each element is read and written at the same stream step, so the transfer
// orders the two accesses itself: no edge between them.

// CHECK-LABEL: func.func @same_place
// CHECK: air.channel.put async @C[]
// CHECK-NEXT: air.channel.get async @C[]
module {
  air.channel @C []
  func.func @same_place(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.channel.put @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// The same through a buffer the function allocates, which the pass wraps in an
// air.execute: still no edge between the put and the get.

// CHECK-LABEL: func.func @same_place_local
// CHECK: %[[A:.*]], %{{.*}} = air.execute -> (memref<4xi32>)
// CHECK: air.channel.put async [%[[A]]] @C[]
// CHECK-NEXT: air.channel.get async [%[[A]]] @C[]
module {
  air.channel @C []
  func.func @same_place_local() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %x = memref.alloc() : memref<4xi32>
    air.channel.put @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// @same_place with the put reading a view of %x: the transfer analysis maps
// the view's elements to their positions in %x, so the pair is ordered by the
// transfer, and the get does not wait for the put (which needs the get to
// start).

// CHECK-LABEL: func.func @same_place_view
// CHECK: air.channel.put async @C[]
// CHECK-NEXT: air.channel.get async @C[]
module {
  air.channel @C []
  func.func @same_place_view(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %v = memref.subview %x[0] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1]>>
    air.channel.put @C[] (%v[] [] []) : (memref<2xi32, strided<[1]>>)
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}
