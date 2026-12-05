//===- memtile_s2mm_shim_ports_npu3.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" | FileCheck %s

// Four shim channels into one AIE4 memtile. South:2 and South:3 reach only
// S2MM 4-7, so the third and fourth flows take S2MM 4 and 5; on S2MM 2 or 3
// the router would detour them over a 32-bit lane.

// CHECK: aie.flow(%[[SHIM:.*]], DMA : 0, %[[MEM:.*]], DMA : 0)
// CHECK: aie.flow(%[[SHIM]], DMA : 1, %[[MEM]], DMA : 1)
// CHECK: aie.flow(%[[SHIM]], DMA : 2, %[[MEM]], DMA : 4)
// CHECK: aie.flow(%[[SHIM]], DMA : 3, %[[MEM]], DMA : 5)

module {
  air.channel @c0 [1]
  air.channel @c1 [1]
  air.channel @c2 [1]
  air.channel @c3 [1]
  air.channel @d [1, 4]
  func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %c2048 = arith.constant 2048 : index
      %c3072 = arith.constant 3072 : index
      air.channel.put @c0[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @c1[] (%arg[%c1024] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @c2[] (%arg[%c2048] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @c3[] (%arg[%c3072] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %b0 = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        %b2 = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        %b3 = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
        air.channel.get @c0[] (%b0[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @c1[] (%b1[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @c2[] (%b2[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @c3[] (%b3[] [] []) : (memref<1024xi32, 1>)
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %i3 = arith.constant 3 : index
        air.channel.put @d[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @d[%i0, %i1] (%b1[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @d[%i0, %i2] (%b2[] [] []) : (memref<1024xi32, 1>)
        air.channel.put @d[%i0, %i3] (%b3[] [] []) : (memref<1024xi32, 1>)
        %h1 = arith.constant 1 : index
        %h4 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h4) {
          %l = memref.alloc() : memref<1024xi32, 2>
          air.channel.get @d[%tx, %ty] (%l[] [] []) : (memref<1024xi32, 2>)
          memref.dealloc %l : memref<1024xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
        memref.dealloc %b2 : memref<1024xi32, 1>
        memref.dealloc %b3 : memref<1024xi32, 1>
      }
    }
    return
  }
}
