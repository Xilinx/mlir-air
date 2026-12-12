//===- memtile_slots_one_writer.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --pass-pipeline="builtin.module(air-opt-memtile-dma-bds{device=npu2},air-to-aie{row-offset=2 col-offset=0 device=npu2 emit-while-loop=true use-lock-race-condition-fix-auto=true})" | FileCheck %s

// A memtile fills four slots of one buffer through one channel and sends each
// slot to a core of its own (dflash qwen3_coder_30b_a3b's weight blocks). The
// fills are copies of one transfer a stride apart, which asks whether they
// can be one iterating BD: they cannot, each slot having its own lock pair.
// Asking must not take any pair: each fill keeps its slot's pair, the one its
// reader waits on, and no other pair is made.

// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0
// CHECK: aie.use_lock(%[[F0:.*]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 256)
// CHECK-NEXT: aie.use_lock(%[[E0:.*]], Release
// CHECK: aie.dma_start(MM2S, 1
// CHECK: aie.use_lock(%[[F1:.*]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 256 len = 256)
// CHECK-NEXT: aie.use_lock(%[[E1:.*]], Release
// CHECK: aie.dma_start(MM2S, 2
// CHECK: aie.use_lock(%[[F2:.*]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 512 len = 256)
// CHECK-NEXT: aie.use_lock(%[[E2:.*]], Release
// CHECK: aie.dma_start(MM2S, 3
// CHECK: aie.use_lock(%[[F3:.*]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 768 len = 256)
// CHECK-NEXT: aie.use_lock(%[[E3:.*]], Release
// CHECK: aie.dma_start(S2MM, 0
// CHECK: aie.use_lock(%[[E0]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 0 len = 256)
// CHECK-NEXT: aie.use_lock(%[[F0]], Release
// CHECK: aie.use_lock(%[[E1]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 256 len = 256)
// CHECK-NEXT: aie.use_lock(%[[F1]], Release
// CHECK: aie.use_lock(%[[E2]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 512 len = 256)
// CHECK-NEXT: aie.use_lock(%[[F2]], Release
// CHECK: aie.use_lock(%[[E3]], AcquireGreaterEqual
// CHECK-NEXT: aie.dma_bd({{.*}} offset = 768 len = 256)
// CHECK-NEXT: aie.use_lock(%[[F3]], Release

air.channel @in [1]
air.channel @o0 [1, 1]
air.channel @o1 [1, 1]
air.channel @o2 [1, 1]
air.channel @o3 [1, 1]
func.func @slots_one_writer(%arg0: memref<*xi32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%x=%arg0) : memref<*xi32> {
    %c0 = arith.constant 0 : index
    %p0 = air.channel.put async @in[%c0] (%x[] [] []) : (memref<*xi32>)
    %p1 = air.channel.put async [%p0] @in[%c0] (%x[] [] []) : (memref<*xi32>)
    %p2 = air.channel.put async [%p1] @in[%c0] (%x[] [] []) : (memref<*xi32>)
    %p3 = air.channel.put async [%p2] @in[%c0] (%x[] [] []) : (memref<*xi32>)
    %1 = air.segment @seg async {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c256_s = arith.constant 256 : index
      %c512_s = arith.constant 512 : index
      %c768_s = arith.constant 768 : index
      %tl, %l2 = air.execute -> (memref<1024xi32, 1>) {
        %al = memref.alloc() : memref<1024xi32, 1>
        air.execute_terminator %al : memref<1024xi32, 1>
      }
      %w0 = air.channel.get async [%tl] @in[%c0_s] (%l2[%c0_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %r0 = air.channel.put async [%w0] @o0[] (%l2[%c0_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %w1 = air.channel.get async [%w0] @in[%c0_s] (%l2[%c256_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %r1 = air.channel.put async [%w1] @o1[] (%l2[%c256_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %w2 = air.channel.get async [%w1] @in[%c0_s] (%l2[%c512_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %r2 = air.channel.put async [%w2] @o2[] (%l2[%c512_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %w3 = air.channel.get async [%w2] @in[%c0_s] (%l2[%c768_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %r3 = air.channel.put async [%w3] @o3[] (%l2[%c768_s] [%c256_s] [%c1_s]) : (memref<1024xi32, 1>)
      %h0 = air.herd @h0 async tile (%hx0, %hy0) in (%sx0=%c1_s, %sy0=%c1_s) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %t0, %b0 = air.execute -> (memref<256xi32, 2>) {
          %al = memref.alloc() : memref<256xi32, 2>
          air.execute_terminator %al : memref<256xi32, 2>
        }
        %g0 = air.channel.get async [%t0] @o0[%hx0, %hy0] (%b0[] [] []) : (memref<256xi32, 2>)
      }
      %h1 = air.herd @h1 async tile (%hx1, %hy1) in (%sx1=%c1_s, %sy1=%c1_s) attributes {x_loc = 1 : i64, y_loc = 2 : i64} {
        %t1, %b1 = air.execute -> (memref<256xi32, 2>) {
          %al = memref.alloc() : memref<256xi32, 2>
          air.execute_terminator %al : memref<256xi32, 2>
        }
        %g1 = air.channel.get async [%t1] @o1[%hx1, %hy1] (%b1[] [] []) : (memref<256xi32, 2>)
      }
      %h2 = air.herd @h2 async tile (%hx2, %hy2) in (%sx2=%c1_s, %sy2=%c1_s) attributes {x_loc = 2 : i64, y_loc = 2 : i64} {
        %t2, %b2 = air.execute -> (memref<256xi32, 2>) {
          %al = memref.alloc() : memref<256xi32, 2>
          air.execute_terminator %al : memref<256xi32, 2>
        }
        %g2 = air.channel.get async [%t2] @o2[%hx2, %hy2] (%b2[] [] []) : (memref<256xi32, 2>)
      }
      %h3 = air.herd @h3 async tile (%hx3, %hy3) in (%sx3=%c1_s, %sy3=%c1_s) attributes {x_loc = 3 : i64, y_loc = 2 : i64} {
        %t3, %b3 = air.execute -> (memref<256xi32, 2>) {
          %al = memref.alloc() : memref<256xi32, 2>
          air.execute_terminator %al : memref<256xi32, 2>
        }
        %g3 = air.channel.get async [%t3] @o3[%hx3, %hy3] (%b3[] [] []) : (memref<256xi32, 2>)
      }
    }
  }
  return
}
