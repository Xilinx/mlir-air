//===- view_of_channel_buffer.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -air-dma-to-channel | FileCheck %s

// A herd reads its channel buffer (i8) as bf16 through memref.view, and
// sends a result out with a DMA, which the pass hoists to the segment. The
// view's air.execute is in that DMA's dependency chain, but the hoisted code
// has no clone of the buffer: the execute becomes a wait there, not a clone
// of the view reading a value of the herd.

// CHECK-LABEL: func.func @view_of_channel_buffer
// CHECK: air.segment
// CHECK-NOT: memref.view
// CHECK: air.herd
// CHECK: memref.view
// CHECK: air.channel.put{{.*}}@channel_

module {
  air.channel @wIn [1]
  func.func @view_of_channel_buffer(%arg0: memref<*xi8>, %arg1: memref<*xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%a0, %a1, %a2) in (%a3=%c1, %a4=%c1, %a5=%c1) args(%w=%arg0, %y=%arg1) : memref<*xi8>, memref<*xbf16> {
      air.segment @seg args(%sw=%w, %sy=%y) : memref<*xi8>, memref<*xbf16> {
        %c1_0 = arith.constant 1 : index
        %c0 = arith.constant 0 : index
        %c2 = arith.constant 2 : index
        %c4736 = arith.constant 4736 : index
        scf.for %j = %c0 to %c2 step %c1_0 {
          air.channel.put @wIn[] (%sw[%c0] [%c4736] [%c1_0]) : (memref<*xi8>)
        }
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy2=%c1_0) args(%out=%sy) : memref<*xbf16> {
          %c0_2 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c2_2 = arith.constant 2 : index
          %cst = arith.constant 0.0 : bf16
          %alloc = memref.alloc() : memref<4736xi8, 2 : i32>
          %o = memref.alloc() : memref<32xbf16, 2 : i32>
          %view = memref.view %alloc[%c0_2][] : memref<4736xi8, 2 : i32> to memref<2368xbf16, 2 : i32>
          scf.for %i = %c0_2 to %c2_2 step %c1_2 {
            air.channel.get @wIn[] (%alloc[] [] []) : (memref<4736xi8, 2 : i32>)
            %v = vector.transfer_read %view[%c0_2], %cst {in_bounds = [true]} : memref<2368xbf16, 2 : i32>, vector<32xbf16>
            vector.transfer_write %v, %o[%c0_2] {in_bounds = [true]} : vector<32xbf16>, memref<32xbf16, 2 : i32>
            air.dma_memcpy_nd (%out[%c0_2] [32] [1], %o[] [] []) : (memref<*xbf16>, memref<32xbf16, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
