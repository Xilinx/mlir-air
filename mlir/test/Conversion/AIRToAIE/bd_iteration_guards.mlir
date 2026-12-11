//===- bd_iteration_guards.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --pass-pipeline="builtin.module(air-opt-memtile-dma-bds{device=npu2},air-to-aie{row-offset=2 col-offset=0 device=npu2 emit-while-loop=true})" -split-input-file | FileCheck %s

// A circular chain of two copies a stride apart folds into one iterating BD
// only if one BD can send both: the second copy here is padded, which the
// unit's BD is not, so the chain keeps both BDs.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK-NOT: bd_iteration
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 512)
// CHECK-NOT: bd_iteration
// CHECK: aie.dma_bd({{.*}} offset = 512 len = 544 {{.*}}const_pad_after = 32

air.channel @in [1]
air.channel @rows [1, 1]
func.func @padded_copy(%arg0: memref<*xbf16>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%x=%arg0) : memref<*xbf16> {
    %c0 = arith.constant 0 : index
    %p0 = air.channel.put async @in[%c0] (%x[] [] []) : (memref<*xbf16>)
    %1 = air.segment @seg async {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c1024 = arith.constant 1024 : index
      %tx, %lx = air.execute -> (memref<1024xbf16, 1>) {
        %al = memref.alloc() : memref<1024xbf16, 1>
        air.execute_terminator %al : memref<1024xbf16, 1>
      }
      %gx = air.channel.get async [%tx] @in[%c0_s] (%lx[] [] []) : (memref<1024xbf16, 1>)
      %s0 = air.channel.put async [%gx] @rows[] (%lx[%c0_s] [%c512] [%c1_s]) : (memref<1024xbf16, 1>)
      %s1 = air.channel.put async [%s0] @rows[] (%lx[%c512] [%c512] [%c1_s]) {pad_before = array<i32: 0>, pad_after = array<i32: 32>} : (memref<1024xbf16, 1>)
      %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
        %t1, %b = air.execute -> (memref<544xbf16, 2>) {
          %al = memref.alloc() : memref<544xbf16, 2>
          air.execute_terminator %al : memref<544xbf16, 2>
        }
        %g1 = air.channel.get async [%t1] @rows[%hx, %hy] (%b[] [] []) : (memref<544xbf16, 2>)
        %g2 = air.channel.get async [%g1] @rows[%hx, %hy] (%b[] [] []) : (memref<544xbf16, 2>)
      }
    }
  }
  return
}

// -----

// Two copies 8193 words apart on a compute tile: an iteration of that stride
// does not fit the tile's step field (8192 words), so the chain keeps both
// BDs rather than an iterating BD the target cannot encode.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem(%{{.*}}tile_0_2)
// CHECK-NOT: bd_iteration
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 16)
// CHECK-NOT: bd_iteration
// CHECK: aie.dma_bd({{.*}} offset = 8193 len = 16)

air.channel @in [1]
air.channel @rows [1, 1]
func.func @wide_stride(%arg0: memref<*xf32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%x=%arg0) : memref<*xf32> {
    %c0 = arith.constant 0 : index
    %p0 = air.channel.put async @in[%c0] (%x[] [] []) : (memref<*xf32>)
    %1 = air.segment @seg async {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %tx, %lx = air.execute -> (memref<32xf32, 1>) {
        %al = memref.alloc() : memref<32xf32, 1>
        air.execute_terminator %al : memref<32xf32, 1>
      }
      %gx = air.channel.get async [%tx] @in[%c0_s] (%lx[] [] []) : (memref<32xf32, 1>)
      %s0 = air.channel.put async [%gx] @rows[] (%lx[%c0_s] [%c16] [%c1_s]) : (memref<32xf32, 1>)
      %s1 = air.channel.put async [%s0] @rows[] (%lx[%c16] [%c16] [%c1_s]) : (memref<32xf32, 1>)
      %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c16_h = arith.constant 16 : index
        %c8193 = arith.constant 8193 : index
        %t1, %b = air.execute -> (memref<8209xf32, 2>) {
          %al = memref.alloc() : memref<8209xf32, 2>
          air.execute_terminator %al : memref<8209xf32, 2>
        }
        %g1 = air.channel.get async [%t1] @rows[%hx, %hy] (%b[%c0_h] [%c16_h] [%c1_h]) : (memref<8209xf32, 2>)
        %g2 = air.channel.get async [%g1] @rows[%hx, %hy] (%b[%c8193] [%c16_h] [%c1_h]) : (memref<8209xf32, 2>)
      }
    }
  }
  return
}
