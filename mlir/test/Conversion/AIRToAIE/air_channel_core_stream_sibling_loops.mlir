//===- air_channel_core_stream_sibling_loops.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu3" -split-input-file | FileCheck %s

// A memtile buffer filled once and sent by two loops in a row, with equal trip
// counts, on an npu_core_stream channel: the cores take the channel at their
// stream port in program order, so the loops are two tasks, each run its trips
// -- [first 512 words] x2, then [1024 words] x2 -- not one circular chain of the
// two BDs (first, all, first, all).

// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%{{.*}} : memref<1024xi32, 1> offset = 0 len = 512)
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%{{.*}} : memref<1024xi32, 1> offset = 0 len = 1024)
// CHECK: aie.dma_start(S2MM

module {
  air.channel @in [1]
  air.channel @w [1, 1] {broadcast_shape = [1, 2], channel_type = "npu_core_stream", core_port = 0}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %i512 = arith.constant 512 : index
        %b = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 4 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b[] [] []) : (memref<1024xi32, 1>)
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b[%i0] [%i512] [%i1]) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b[] [] []) : (memref<1024xi32, 1>)
        }
        %h1 = arith.constant 1 : index
        %h2 = arith.constant 2 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h2) {
          %l = memref.alloc() : memref<64xi32, 2>
          %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
          func.call @kernel(%l, %w) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Two memtile buffers, each sent by a loop of its own, in a row (a head's
// blocks, then the next head's): [b0] x2, then [b1] x2.

// CHECK-LABEL: aie.device(npu3)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_bd(%[[B0:.*]] : memref<1024xi32, 1> offset = 0 len = 1024)
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK-NOT: aie.dma_bd(%[[B0]]
// CHECK: aie.dma_bd(%{{.*}} : memref<1024xi32, 1> offset = 0 len = 1024)
// CHECK: aie.dma_start(S2MM

module {
  air.channel @in [1]
  air.channel @w [1, 1] {broadcast_shape = [1, 2], channel_type = "npu_core_stream", core_port = 0}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
  func.func @f(%a: memref<4096xi32>) {
    air.launch () in () args(%arg = %a) : memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %c2048 = arith.constant 2048 : index
      air.channel.put @in[] (%arg[%c0] [%c1024] [%c1]) : (memref<4096xi32>)
      air.channel.put @in[] (%arg[%c1024] [%c1024] [%c1]) : (memref<4096xi32>)
      air.segment @seg {
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i2 = arith.constant 2 : index
        %b0 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 2 : i32} : memref<1024xi32, 1>
        %b1 = memref.alloc() {air.memtile_col = 0 : i32, air.refeed_count = 2 : i32} : memref<1024xi32, 1>
        air.channel.get @in[] (%b0[] [] []) : (memref<1024xi32, 1>)
        air.channel.get @in[] (%b1[] [] []) : (memref<1024xi32, 1>)
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b0[] [] []) : (memref<1024xi32, 1>)
        }
        scf.for %t = %i0 to %i2 step %i1 {
          air.channel.put @w[%i0, %i0] (%b1[] [] []) : (memref<1024xi32, 1>)
        }
        %h1 = arith.constant 1 : index
        %h2 = arith.constant 2 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h2) {
          %l = memref.alloc() : memref<64xi32, 2>
          %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
          func.call @kernel(%l, %w) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Four loops in a row over two memtile buffers, b0 x2, b1 x2, b0 x2, b1 x2:
// four tasks. The last two loops send what the first two do, but after them,
// so they are not folded onto the first two.

// CHECK-LABEL: aie.device(npu3)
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
  air.channel @w [1, 1] {broadcast_shape = [1, 2], channel_type = "npu_core_stream", core_port = 0}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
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
          %l = memref.alloc() : memref<64xi32, 2>
          %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
          func.call @kernel(%l, %w) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Two loops in a row over the same two buffers in opposite orders, [b0, b1] x2
// then [b1, b0] x2: two tasks, not one rotation over the four sends.

// CHECK-LABEL: aie.device(npu3)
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
  air.channel @w [1, 1] {broadcast_shape = [1, 2], channel_type = "npu_core_stream", core_port = 0}
  func.func private @kernel(memref<64xi32, 2>, !air.stream)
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
          %l = memref.alloc() : memref<64xi32, 2>
          %w = air.channel.stream_get @w[%tx, %ty] : !air.stream
          func.call @kernel(%l, %w) : (memref<64xi32, 2>, !air.stream) -> ()
          memref.dealloc %l : memref<64xi32, 2>
        }
        memref.dealloc %b0 : memref<1024xi32, 1>
        memref.dealloc %b1 : memref<1024xi32, 1>
      }
    }
    return
  }
}
