//===- channel_transfer_needs_copy.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -split-input-file -verify-diagnostics

// A put reads an element that a later get on the same channel overwrites, but
// their transfer writes the element first. No order of the two is correct
// without a copy of the put's source, and the program is rejected.

// The get writes %x[0..4) at stream steps 0-3; the second put reads %x[0..2)
// at steps 2-3.

module {
  air.channel @C []
  func.func @needs_copy(%a : memref<4xi32>, %x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.channel.put @C[] (%a[%c0] [%c2] [%c1]) : (memref<4xi32>)
    // expected-error @+1 {{reads an element that a later channel get on the same channel overwrites}}
    air.channel.put @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    // expected-note @+1 {{the get}}
    air.channel.get @C[] (%x[%c0] [%c4] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// The first get writes %x[0..2) at steps 0-1, though the put before it reads
// %x[0..2) at steps 2-3, for the second get.

module {
  air.channel @C []
  func.func @two_gets(%a : memref<4xi32>, %x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.channel.put @C[] (%a[%c0] [%c2] [%c1]) : (memref<4xi32>)
    // expected-error @+1 {{reads an element that a later channel get on the same channel overwrites}}
    air.channel.put @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    // expected-note @+1 {{the get}}
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// @needs_copy with the second put reading a view of %x: its elements are
// %x[0..2).

module {
  air.channel @C []
  func.func @needs_copy_view(%a : memref<4xi32>, %x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %v = memref.subview %x[0] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1]>>
    air.channel.put @C[] (%a[%c0] [%c2] [%c1]) : (memref<4xi32>)
    // expected-error @+1 {{reads an element that a later channel get on the same channel overwrites}}
    air.channel.put @C[] (%v[] [] []) : (memref<2xi32, strided<[1]>>)
    // expected-note @+1 {{the get}}
    air.channel.get @C[] (%x[%c0] [%c4] [%c1]) : (memref<4xi32>)
    return
  }
}
