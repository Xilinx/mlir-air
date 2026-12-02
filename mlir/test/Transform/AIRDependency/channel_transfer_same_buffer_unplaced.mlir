//===- channel_transfer_same_buffer_unplaced.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -split-input-file -verify-diagnostics

// A put and a get that move data to each other through one buffer, where the
// stream steps of the transfer are not known. A token edge between them can
// deadlock, and no edge can race, so the pass refuses them.

// A padded put: its padding takes stream steps the transfer analysis does not
// model.

module {
  air.channel @C []
  func.func @padded_put(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    // expected-note@+1 {{the put}}
    air.channel.put @C[] (%x[%c0] [%c1] [%c1]) {pad_before = array<i32: 1>, pad_after = array<i32: 0>} : (memref<4xi32>)
    // expected-error@+1 {{the stream steps of their transfer are not known}}
    air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// Endpoints in a loop: their stream steps are not tracked.

module {
  air.channel @C []
  func.func @in_loop(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      // expected-note@+1 {{the put}}
      air.channel.put @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
      // expected-error@+1 {{the stream steps of their transfer are not known}}
      air.channel.get @C[] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    }
    return
  }
}


// -----

// The get reaches the buffer through a view, and the put's slot index is only
// known at run time.

module {
  air.channel @C [2]
  func.func @view_runtime_slot(%x : memref<4xi32>, %s : index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    // expected-note@+1 {{the put}}
    air.channel.put @C[%s] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    %v = memref.subview %x[0] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1]>>
    // expected-error@+1 {{the stream steps of their transfer are not known}}
    air.channel.get @C[%c0] (%v[] [] []) : (memref<2xi32, strided<[1]>>)
    return
  }
}

// -----

// Endpoints of different slots, named by constant indices, do not share a
// transfer: the memory tracing orders them as before.

module {
  air.channel @C [2]
  func.func @different_slots(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      air.channel.put @C[%c0] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
      air.channel.get @C[%c1] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    }
    return
  }
}

// -----

// A broadcast channel: the put at [0] feeds the gets at [0] and [1], so
// different indices do not make different transfers.

module {
  air.channel @B [1] {broadcast_shape = [2]}
  func.func @broadcast(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      // expected-note@+1 {{the put}}
      air.channel.put @B[%c0] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
      // expected-error@+1 {{the stream steps of their transfer are not known}}
      air.channel.get @B[%c1] (%x[%c0] [%c2] [%c1]) : (memref<4xi32>)
    }
    return
  }
}

// -----

// The get writes the buffer through a reshape of it.

module {
  air.channel @C []
  func.func @get_through_reshape(%x : memref<2x2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    // expected-note@+1 {{the put}}
    air.channel.put @C[] (%x[%c0, %c0] [%c1, %c1] [%c2, %c1]) {pad_before = array<i32: 0, 1>, pad_after = array<i32: 0, 0>} : (memref<2x2xi32>)
    %flat = memref.collapse_shape %x [[0, 1]] : memref<2x2xi32> into memref<4xi32>
    // expected-error@+1 {{the stream steps of their transfer are not known}}
    air.channel.get @C[] (%flat[%c0] [%c2] [%c1]) : (memref<4xi32>)
    return
  }
}

// -----

// The get is in a herd, on the herd's argument for the buffer the put reads.

module {
  air.channel @C []
  func.func @get_in_herd(%x : memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    // expected-note@+1 {{the put}}
    air.channel.put @C[] (%x[%c0] [%c1] [%c1]) {pad_before = array<i32: 1>, pad_after = array<i32: 0>} : (memref<4xi32>)
    air.herd tile (%tx, %ty) in (%sx = %c1, %sy = %c1) args(%a = %x) : memref<4xi32> {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      // expected-error@+1 {{the stream steps of their transfer are not known}}
      air.channel.get @C[] (%a[%c0_0] [%c2_0] [%c1_0]) : (memref<4xi32>)
    }
    return
  }
}
