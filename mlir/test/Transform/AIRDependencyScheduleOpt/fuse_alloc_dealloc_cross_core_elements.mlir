//===- fuse_alloc_dealloc_cross_core_elements.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-alloc-dealloc | FileCheck %s

// An L1 buffer allocated outside a herd is one buffer shared by the herd's
// cores. Here each core writes and reads it, but tile x writes row x and, after
// the other tile's signal, sends row 1-x: it reads elements only the other core
// writes. Giving each core a private copy would send unwritten data, so the
// alloc must stay outside the herd.

// CHECK-LABEL: func.func @swap_rows_signalled
// CHECK: memref.alloc() : memref<2x4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2x4xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2x4xi32, 2 : i32>

module {
  air.channel @In [2, 1]
  air.channel @Sig [2, 1]
  air.channel @Out [2, 1]
  func.func @swap_rows_signalled(%in: memref<8xi32>, %out: memref<8xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %i0 = air.channel.put async @In[%c0, %c0] (%in[%c0] [%c4] [%c1]) : (memref<8xi32>)
    %i1 = air.channel.put async @In[%c1, %c0] (%in[%c4] [%c4] [%c1]) : (memref<8xi32>)
    %o0 = air.channel.get async @Out[%c0, %c0] (%out[%c0] [%c4] [%c1]) : (memref<8xi32>)
    %o1 = air.channel.get async @Out[%c1, %c0] (%out[%c4] [%c4] [%c1]) : (memref<8xi32>)
    %0 = air.segment @s async {
      %c2 = arith.constant 2 : index
      %cc1 = arith.constant 1 : index
      %t, %a = air.execute -> (memref<2x4xi32, 2 : i32>) {
        %al = memref.alloc() : memref<2x4xi32, 2 : i32>
        air.execute_terminator %al : memref<2x4xi32, 2 : i32>
      }
      %h = air.herd @h async [%t] tile (%x, %y) in (%sx=%c2, %sy=%cc1) args(%buf=%a) : memref<2x4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k4 = arith.constant 4 : index
        %ts, %s = air.execute -> (memref<1xi32, 2 : i32>) {
          %sa = memref.alloc() : memref<1xi32, 2 : i32>
          air.execute_terminator %sa : memref<1xi32, 2 : i32>
        }
        %o = arith.subi %k1, %x : index
        // write my row x
        %g = air.channel.get async @In[%x, %y] (%buf[%x, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
        // signal the other tile (one element of my row) once my row is written
        %sp = air.channel.put async [%g] @Sig[%o, %y] (%buf[%x, %k0] [%k1, %k1] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
        // wait for the other tile's signal, then send the other tile's row
        %sg = air.channel.get async [%ts] @Sig[%x, %y] (%s[] [] []) : (memref<1xi32, 2 : i32>)
        %p = air.channel.put async [%sg, %g] @Out[%x, %y] (%buf[%o, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
      }
      %d = air.execute [%h] {
        memref.dealloc %a : memref<2x4xi32, 2 : i32>
      }
    }
    return
  }
}
