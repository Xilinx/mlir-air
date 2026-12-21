//===- access_overlap.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// Accesses to one buffer at offsets that differ by a known amount: a read
// that starts where the write ends does not wait for it; one that overlaps
// it, or reads the same elements, does.

// CHECK-LABEL: func.func @pattern_offsets
// CHECK: %[[A:.*]], %{{.*}} = air.execute -> (memref<64xi32, 1>)
// CHECK: %[[G:.*]] = air.channel.get async [%[[A]]]  @in[]
// CHECK: air.channel.put async [%[[A]]]  @a[]
// CHECK: air.channel.put async [%[[G]]]  @b[]
// CHECK: air.channel.put async [%[[G]]]  @c[]

// Two different function arguments do not alias; the same one does.

// CHECK-LABEL: func.func @function_arguments
// CHECK: %[[G:.*]] = air.channel.get async  @in[]
// CHECK: air.channel.put async  @a[]
// CHECK: air.channel.put async [%[[G]]]  @b[]

// The second get conflicts with the first get and with the put, which waits
// for the first get: it only lists the put.

// CHECK-LABEL: func.func @redundant_deps
// CHECK: %[[G:.*]] = air.channel.get async [%{{.*}}]  @in[]
// CHECK: %[[P:.*]] = air.channel.put async [%[[G]]]  @a[]
// CHECK: air.channel.get async [%[[P]]]  @in[]

#map8 = affine_map<()[s0] -> (s0 + 8)>
#map16 = affine_map<()[s0] -> (s0 + 16)>
module {
  air.channel @in [1]
  air.channel @a [1]
  air.channel @b [1]
  air.channel @c [1]

  func.func @pattern_offsets(%x: index) {
    %c1 = arith.constant 1 : index
    air.segment @s args(%sx=%x) : index {
      %c1_s = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %buf = memref.alloc() : memref<64xi32, 1>
      %x16 = affine.apply #map16()[%sx]
      %x8 = affine.apply #map8()[%sx]
      air.channel.get @in[] (%buf[%sx] [%c16] [%c1_s]) : (memref<64xi32, 1>)
      air.channel.put @a[] (%buf[%x16] [%c16] [%c1_s]) : (memref<64xi32, 1>)
      air.channel.put @b[] (%buf[%x8] [%c16] [%c1_s]) : (memref<64xi32, 1>)
      air.channel.put @c[] (%buf[%sx] [%c16] [%c1_s]) : (memref<64xi32, 1>)
      memref.dealloc %buf : memref<64xi32, 1>
    }
    return
  }

  func.func @function_arguments(%p: memref<64xi32>, %q: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%i) in (%si=%c1) args(%lp=%p, %lq=%q) : memref<64xi32>, memref<64xi32> {
      air.channel.get @in[] (%lp[] [] []) : (memref<64xi32>)
      air.channel.put @a[] (%lq[] [] []) : (memref<64xi32>)
      air.channel.put @b[] (%lp[] [] []) : (memref<64xi32>)
    }
    return
  }

  func.func @redundant_deps() {
    %c1 = arith.constant 1 : index
    air.segment @s2 {
      %buf = memref.alloc() : memref<64xi32, 1>
      air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 1>)
      air.channel.put @a[] (%buf[] [] []) : (memref<64xi32, 1>)
      air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 1>)
      memref.dealloc %buf : memref<64xi32, 1>
    }
    return
  }
}
