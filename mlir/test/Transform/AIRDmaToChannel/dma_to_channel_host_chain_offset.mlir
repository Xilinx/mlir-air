//===- dma_to_channel_host_chain_offset.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel -canonicalize -cse -split-input-file -verify-diagnostics | FileCheck %s

// A memtile transfer in a loop of its segment at a run-time offset (and
// length) is a host chain whose issue carries both: the elements the offset
// adds (the run-time offset times its axis' stride), and the outer length.
// The transfer keeps the static part of its offset (0 here: the whole
// buffer, the largest size) and is marked as having a BD of its own
// (air.host_chain_offset).

// CHECK-LABEL: func.func @offset
// CHECK: air.segment @seg
// CHECK: %[[OFF:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[LEN:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[ELEMS:.*]] = arith.muli %[[OFF]], %c256 : index
// CHECK: air.channel.issue @kin_l2[] offset(%[[ELEMS]] : index) length(%[[LEN]]) {air.host_chain, air.length_bound = 16 : i64
// CHECK: scf.for
// CHECK: air.channel.put @kin_l2[] (%{{.*}}[] [] []) {air.host_chain = {{[0-9]+}} : i64, air.host_chain_offset}
module {
  air.channel @kin []
  air.channel @kin_l2 []
  air.channel @yout []
  func.func @offset(%x: memref<16x256xi32>, %y: memref<16x256xi32>, %o: i32, %l: i32) {
    air.launch () in () args(%x0=%x, %y0=%y, %o0=%o, %l0=%l) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
      air.segment @seg args(%xs=%x0, %ys=%y0, %os=%o0, %ls=%l0) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c256 = arith.constant 256 : index
        %off = arith.index_cast %os : i32 to index
        %len = arith.index_cast %ls : i32 to index
        %l2 = memref.alloc() : memref<16x256xi32, 1 : i32>
        air.channel.put @kin[] (%xs[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        air.channel.get @kin[] (%l2[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        scf.for %t = %c0 to %c2 step %c1 {
          air.channel.put @kin_l2[] (%l2[%off, %c0] [%len, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %buf = memref.alloc() : memref<16x256xi32, 2 : i32>
          scf.for %t = %c0_h to %c2_h step %c1_h {
            air.channel.get @kin_l2[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
            air.channel.put @yout[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
          }
        }
        scf.for %t = %c0 to %c2 step %c1 {
          air.channel.get @yout[] (%ys[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        }
      }
    }
    return
  }
}

// -----

// Only the offset is run-time: the issue's length is the static outer size.
// CHECK-LABEL: func.func @offset_only
// CHECK: %[[OFF:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[ELEMS:.*]] = arith.muli %[[OFF]], %c256 : index
// CHECK: air.channel.issue @kin_l2[] offset(%[[ELEMS]] : index) length(%c16) {air.host_chain
// CHECK: air.channel.put @kin_l2[] {{.*}}air.host_chain_offset
module {
  air.channel @kin []
  air.channel @kin_l2 []
  air.channel @yout []
  func.func @offset_only(%x: memref<16x256xi32>, %y: memref<16x256xi32>, %o: i32, %l: i32) {
    air.launch () in () args(%x0=%x, %y0=%y, %o0=%o, %l0=%l) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
      air.segment @seg args(%xs=%x0, %ys=%y0, %os=%o0, %ls=%l0) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c256 = arith.constant 256 : index
        %off = arith.index_cast %os : i32 to index
        %len = arith.index_cast %ls : i32 to index
        %l2 = memref.alloc() : memref<16x256xi32, 1 : i32>
        air.channel.put @kin[] (%xs[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        air.channel.get @kin[] (%l2[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        scf.for %t = %c0 to %c2 step %c1 {
          air.channel.put @kin_l2[] (%l2[%off, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %buf = memref.alloc() : memref<16x256xi32, 2 : i32>
          scf.for %t = %c0_h to %c2_h step %c1_h {
            air.channel.get @kin_l2[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
            air.channel.put @yout[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
          }
        }
        scf.for %t = %c0 to %c2 step %c1 {
          air.channel.get @yout[] (%ys[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        }
      }
    }
    return
  }
}

// -----

// Outside a host chain (no loop of its segment around it, its channel its
// own), the host cannot set an L2 transfer's offset.

module {
  air.channel @kin []
  air.channel @kin_l2 []
  air.channel @yout []
  func.func @not_a_chain(%x: memref<16x256xi32>, %y: memref<16x256xi32>, %o: i32, %l: i32) {
    air.launch () in () args(%x0=%x, %y0=%y, %o0=%o, %l0=%l) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
      air.segment @seg args(%xs=%x0, %ys=%y0, %os=%o0, %ls=%l0) : memref<16x256xi32>, memref<16x256xi32>, i32, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c256 = arith.constant 256 : index
        %off = arith.index_cast %os : i32 to index
        %len = arith.index_cast %ls : i32 to index
        %l2 = memref.alloc() : memref<16x256xi32, 1 : i32>
        air.channel.put @kin[] (%xs[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        air.channel.get @kin[] (%l2[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        // expected-error @+1 {{a run-time offset of an L2 transfer is set by the host only in a host chain}}
        air.channel.put @kin_l2[] (%l2[%off, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32, 1 : i32>)
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %buf = memref.alloc() : memref<16x256xi32, 2 : i32>
          scf.for %t = %c0_h to %c2_h step %c1_h {
            air.channel.get @kin_l2[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
            air.channel.put @yout[] (%buf[] [] []) : (memref<16x256xi32, 2 : i32>)
          }
        }
        scf.for %t = %c0 to %c2 step %c1 {
          air.channel.get @yout[] (%ys[%c0, %c0] [%c16, %c256] [%c256, %c1]) : (memref<16x256xi32>)
        }
      }
    }
    return
  }
}
