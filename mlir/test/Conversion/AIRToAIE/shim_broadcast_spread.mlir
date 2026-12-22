//===- shim_broadcast_spread.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s

// Two broadcasts out of DDR to the memtiles of three columns, next to one
// transfer a column (@q). A broadcast's bucket column is only its first
// destination's (column 0); the broadcasts go to the shim tiles with the
// fewest channels in use, not both onto column 0's next to @q's.

// CHECK-LABEL: aie.device(npu3)
// CHECK-DAG: aie.shim_dma_allocation @air_q_0(%[[S0:[a-z_0-9]+]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_q_1(%[[S1:[a-z_0-9]+]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_x0(%[[S0]], MM2S, 1)
// CHECK-DAG: aie.shim_dma_allocation @air_x1(%[[S1]], MM2S, 1)

module {
  air.channel @x0 [1, 1] {broadcast_shape = [1, 3]}
  air.channel @x1 [1, 1] {broadcast_shape = [1, 3]}
  air.channel @q [3]
  air.channel @w [3]
  func.func @f(%a: memref<4096xi32>, %b: memref<4096xi32>) {
    air.launch () in () args(%pa = %a, %pb = %b) : memref<4096xi32>, memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      air.channel.put @q[%c0] (%pb[%c0] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @q[%c1] (%pb[%c256] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @q[%c2] (%pb[%c512] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @x0[%c0, %c0] (%pa[%c0] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @x1[%c0, %c0] (%pa[%c256] [%c256] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %i3 = arith.constant 3 : index
        %i256 = arith.constant 256 : index
        %i512 = arith.constant 512 : index
        %b0 = memref.alloc() {air.memtile_col = 0 : i32} : memref<768xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 1 : i32} : memref<768xi32, 1>
        %b2 = memref.alloc() {air.memtile_col = 2 : i32} : memref<768xi32, 1>
        air.channel.get @q[%i0] (%b0[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @q[%i1] (%b1[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @q[%i2] (%b2[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i0] (%b0[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i1] (%b1[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i2] (%b2[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i0] (%b0[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i1] (%b1[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i2] (%b2[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.put @w[%i0] (%b0[] [] []) : (memref<768xi32, 1>)
        air.channel.put @w[%i1] (%b1[] [] []) : (memref<768xi32, 1>)
        air.channel.put @w[%i2] (%b2[] [] []) : (memref<768xi32, 1>)
        air.herd @h tile (%tx, %ty) in (%sx = %i3, %sy = %i1) {
          %l = memref.alloc() : memref<768xi32, 2>
          air.channel.get @w[%tx] (%l[] [] []) : (memref<768xi32, 2>)
          memref.dealloc %l : memref<768xi32, 2>
        }
        memref.dealloc %b0 : memref<768xi32, 1>
        memref.dealloc %b1 : memref<768xi32, 1>
        memref.dealloc %b2 : memref<768xi32, 1>
      }
    }
    return
  }
}

// -----

// The same with @x1 pinned to shim channel 2 (air.shim_dma_channel): a pinned
// broadcast keeps its bucket column's shim tile.

// CHECK-LABEL: aie.device(npu3)
// CHECK-DAG: aie.shim_dma_allocation @air_q_0(%[[S0:[a-z_0-9]+]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_x0(%[[S0]], MM2S, 1)
// CHECK-DAG: aie.shim_dma_allocation @air_x1(%[[S0]], MM2S, 2)

module {
  air.channel @x0 [1, 1] {broadcast_shape = [1, 3]}
  air.channel @x1 [1, 1] {air.shim_dma_channel = 2 : i32, broadcast_shape = [1, 3]}
  air.channel @q [3]
  air.channel @w [3]
  func.func @f(%a: memref<4096xi32>, %b: memref<4096xi32>) {
    air.launch () in () args(%pa = %a, %pb = %b) : memref<4096xi32>, memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      air.channel.put @q[%c0] (%pb[%c0] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @q[%c1] (%pb[%c256] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @q[%c2] (%pb[%c512] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @x0[%c0, %c0] (%pa[%c0] [%c256] [%c1]) : (memref<4096xi32>)
      air.channel.put @x1[%c0, %c0] (%pa[%c256] [%c256] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %i3 = arith.constant 3 : index
        %i256 = arith.constant 256 : index
        %i512 = arith.constant 512 : index
        %b0 = memref.alloc() {air.memtile_col = 0 : i32} : memref<768xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 1 : i32} : memref<768xi32, 1>
        %b2 = memref.alloc() {air.memtile_col = 2 : i32} : memref<768xi32, 1>
        air.channel.get @q[%i0] (%b0[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @q[%i1] (%b1[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @q[%i2] (%b2[%i0] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i0] (%b0[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i1] (%b1[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x0[%i0, %i2] (%b2[%i256] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i0] (%b0[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i1] (%b1[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.get @x1[%i0, %i2] (%b2[%i512] [%i256] [%i1]) : (memref<768xi32, 1>)
        air.channel.put @w[%i0] (%b0[] [] []) : (memref<768xi32, 1>)
        air.channel.put @w[%i1] (%b1[] [] []) : (memref<768xi32, 1>)
        air.channel.put @w[%i2] (%b2[] [] []) : (memref<768xi32, 1>)
        air.herd @h tile (%tx, %ty) in (%sx = %i3, %sy = %i1) {
          %l = memref.alloc() : memref<768xi32, 2>
          air.channel.get @w[%tx] (%l[] [] []) : (memref<768xi32, 2>)
          memref.dealloc %l : memref<768xi32, 2>
        }
        memref.dealloc %b0 : memref<768xi32, 1>
        memref.dealloc %b1 : memref<768xi32, 1>
        memref.dealloc %b2 : memref<768xi32, 1>
      }
    }
    return
  }
}
