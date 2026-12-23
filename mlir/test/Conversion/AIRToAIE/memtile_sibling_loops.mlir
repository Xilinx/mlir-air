//===- memtile_sibling_loops.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" -split-input-file | FileCheck %s

// A memtile sends a channel in loops one after the other, which a core takes
// in loops one after the other too. Four loops over two buffers, b0 x2, b1 x2,
// b0 x2, b1 x2: four tasks. The last two loops send what the first two do, but
// after them, so they are not folded onto the first two.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B0:buf[0-9]+]] : memref<1024xi32, 1>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B1:buf[0-9]+]] : memref<1024xi32, 1>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B0]] : memref<1024xi32, 1>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B1]] : memref<1024xi32, 1>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(S2MM

module {
  air.channel @in [1]
  air.channel @w [1, 1] {broadcast_shape = [1, 2]}
    func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @in[] (%arg[%c1024] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %b0 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<1024xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b0[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @in[] (%b1[] [] []) : (memref<1024xi32, 1>)
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b1[] [] []) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b1[] [] []) : (memref<1024xi32, 1>)
        }
        %h1 = arith.constant 1 : index
        %h2 = arith.constant 2 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h2) {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k2 = arith.constant 2 : index
          %l = memref.alloc() : memref<1024xi32, 2>
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          memref.dealloc %l : memref<1024xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Two loops over the same two buffers in opposite orders, [b0, b1] x2 then
// [b1, b0] x2: two tasks, not one rotation over the four sends.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B0:buf[0-9]+]] : memref<1024xi32, 1>
// CHECK: aie.dma_bd(%[[B1:buf[0-9]+]] : memref<1024xi32, 1>
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B1]] : memref<1024xi32, 1>
// CHECK: aie.dma_bd(%[[B0]] : memref<1024xi32, 1>
// CHECK: aie.dma_start(S2MM

module {
  air.channel @in [1]
  air.channel @w [1, 1] {broadcast_shape = [1, 2]}
    func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @in[] (%arg[%c1024] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %b0 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<1024xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b0[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @in[] (%b1[] [] []) : (memref<1024xi32, 1>)
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
          air.channel.put @w[%i0, %i0] (%b1[] [] []) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b1[] [] []) : (memref<1024xi32, 1>)
          air.channel.put @w[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
        }
        %h1 = arith.constant 1 : index
        %h2 = arith.constant 2 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h2) {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k2 = arith.constant 2 : index
          %l = memref.alloc() : memref<1024xi32, 2>
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          scf.for %t = %k0 to %k2 step %k1 {
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
            air.channel.get @w[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          }
          memref.dealloc %l : memref<1024xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
      }
    }
    return
  }
}
