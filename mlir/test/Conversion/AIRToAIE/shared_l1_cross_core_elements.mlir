//===- shared_l1_cross_core_elements.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu1 row-offset=2' --split-input-file -verify-diagnostics

// Every core writes and reads the buffer, but core ty reads the element core
// 1-ty writes: the cores communicate through it, so it is one shared buffer,
// not a copy per core, and it has no counting tokens to order the accesses.

module {
  func.func @swap_elements() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %buf = memref.alloc() : memref<2xi32, 2 : i32>
        // expected-note @below {{accessed by the core at (1, 2)}}
        // expected-note @below {{accessed by the core at (1, 3)}}
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf) : memref<2xi32, 2 : i32> {
          %k1 = arith.constant 1 : index
          %v = arith.index_cast %ty : index to i32
          memref.store %v, %b[%ty] : memref<2xi32, 2 : i32>
          %o = arith.subi %k1, %ty : index
          %w = memref.load %b[%o] : memref<2xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<2xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// The same exchange through channels: each tile's DMA would read and write
// the buffer, and a DMA can only use locks on its own tile.

air.channel @In [2, 1]
air.channel @Out [2, 1]
func.func @swap_rows_dma(%in: memref<8xi32>, %out: memref<8xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%a) in (%sa=%c1) {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %cc1 = arith.constant 1 : index
      // expected-error @+1 {{accessed by the DMAs of 2 tiles}}
      %buf = memref.alloc() : memref<2x4xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%cc1) args(%b=%buf) : memref<2x4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k4 = arith.constant 4 : index
        %o = arith.subi %k1, %x : index
        air.channel.get @In[%x, %y] (%b[%x, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
        air.channel.put @Out[%x, %y] (%b[%o, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
      }
      memref.dealloc %buf : memref<2x4xi32, 2 : i32>
    }
  }
  return
}
