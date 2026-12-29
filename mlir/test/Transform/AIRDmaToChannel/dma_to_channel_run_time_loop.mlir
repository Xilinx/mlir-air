//===- dma_to_channel_run_time_loop.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel -canonicalize -cse -split-input-file | FileCheck %s

// A segment's host transfers in a loop of a run-time trip count leave the
// segment together, in one loop: each trip issues every channel's transfers
// of that trip. A memtile transfer with a run-time length in such a loop is a
// host chain whose issue counts its runs per dispatch (the loop's trips).

// CHECK-LABEL: func.func @window
// CHECK: air.launch
// CHECK: scf.for
// CHECK-NEXT: air.channel.put @kin[]
// CHECK-NEXT: air.channel.get @yout[]
// CHECK-NEXT: }
// CHECK-NOT: scf.for {{.*}} {
// CHECK: air.segment @seg
// CHECK: air.channel.issue @kin_l2[] length(%{{.*}}) count(%{{.*}}) {air.host_chain, air.length_bound = 8 : i64
// CHECK: scf.for
// CHECK: air.channel.get @kin[]
// CHECK-NEXT: air.channel.put @kin_l2[] (%{{.*}}[] [] []) {air.host_chain = {{[0-9]+}} : i64}
module {
  air.channel @kin []
  air.channel @kin_l2 []
  air.channel @yout []
  func.func @window(%x: memref<4x8x256xi32>, %y: memref<4x8x256xi32>, %n: i32, %l: i32) {
    air.launch () in () args(%x0=%x, %y0=%y, %n0=%n, %l0=%l) : memref<4x8x256xi32>, memref<4x8x256xi32>, i32, i32 {
      air.segment @seg args(%xs=%x0, %ys=%y0, %ns=%n0, %ls=%l0) : memref<4x8x256xi32>, memref<4x8x256xi32>, i32, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c256 = arith.constant 256 : index
        %c2048 = arith.constant 2048 : index
        %g = arith.index_cast %ns : i32 to index
        %len = arith.index_cast %ls : i32 to index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        scf.for %t = %c0 to %g step %c1 {
          air.channel.get @kin[] (%l2[%c0, %c0] [%c8, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
          air.channel.put @kin_l2[] (%l2[%c0, %c0] [%len, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
        }
        scf.for %w = %c0 to %g step %c1 {
          air.channel.put @kin[] (%xs[%w, %c0, %c0] [%c1, %c8, %c256] [%c2048, %c256, %c1]) : (memref<4x8x256xi32>)
          air.channel.get @yout[] (%ys[%w, %c0, %c0] [%c1, %c8, %c256] [%c2048, %c256, %c1]) : (memref<4x8x256xi32>)
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%hg=%g) : index {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %buf = memref.alloc() : memref<8x256xi32, 2 : i32>
          scf.for %t = %c0_h to %hg step %c1_h {
            air.channel.get @kin_l2[] (%buf[] [] []) : (memref<8x256xi32, 2 : i32>)
            air.channel.put @yout[] (%buf[] [] []) : (memref<8x256xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}

// -----

// The same with the run-time loop inside a loop of a fixed trip count: the
// outer loop's transfers leave together.

// CHECK-LABEL: func.func @nested
// CHECK: air.launch
// CHECK: scf.for
// CHECK: scf.for
// CHECK-NEXT: air.channel.put @kin2[]
// CHECK-NEXT: air.channel.get @yout2[]
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK: air.segment @seg
module {
  air.channel @kin2 []
  air.channel @yout2 []
  func.func @nested(%x: memref<4x8x256xi32>, %y: memref<4x8x256xi32>, %n: i32) {
    air.launch () in () args(%x0=%x, %y0=%y, %n0=%n) : memref<4x8x256xi32>, memref<4x8x256xi32>, i32 {
      air.segment @seg args(%xs=%x0, %ys=%y0, %ns=%n0) : memref<4x8x256xi32>, memref<4x8x256xi32>, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c8 = arith.constant 8 : index
        %c256 = arith.constant 256 : index
        %c2048 = arith.constant 2048 : index
        %g = arith.index_cast %ns : i32 to index
        scf.for %o = %c0 to %c2 step %c1 {
          scf.for %w = %c0 to %g step %c1 {
            air.channel.put @kin2[] (%xs[%w, %c0, %c0] [%c1, %c8, %c256] [%c2048, %c256, %c1]) : (memref<4x8x256xi32>)
            air.channel.get @yout2[] (%ys[%w, %c0, %c0] [%c1, %c8, %c256] [%c2048, %c256, %c1]) : (memref<4x8x256xi32>)
          }
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%hg=%g) : index {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %n2 = arith.muli %hg, %c2_h : index
          %buf = memref.alloc() : memref<8x256xi32, 2 : i32>
          scf.for %t = %c0_h to %n2 step %c1_h {
            air.channel.get @kin2[] (%buf[] [] []) : (memref<8x256xi32, 2 : i32>)
            air.channel.put @yout2[] (%buf[] [] []) : (memref<8x256xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
