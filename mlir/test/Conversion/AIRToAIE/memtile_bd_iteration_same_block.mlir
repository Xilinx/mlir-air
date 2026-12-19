//===- memtile_bd_iteration_same_block.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --pass-pipeline="builtin.module(air-opt-memtile-dma-bds{device=npu2},air-to-aie{row-offset=2 col-offset=0 device=npu2 emit-while-loop=true},canonicalize)" | FileCheck %s

// As memtile_bd_iteration.mlir, but the memtile sends one row's block three
// times in turn (x[0], x[0], x[0], x[1], ...), a core loop taking each block
// into three buffers: three iterating BDs of one buffer at one address. Each
// BD advances its own address, so they stay three BDs after canonicalization
// -- merged into one (identical blocks fold), its address would advance on
// each of the three runs, sending x[0], x[1], x[2], x[3], x[0], ...

// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, {{.*}}, ^[[BB:.*]], ^
// CHECK: ^[[BB]]:
// CHECK: aie.dma_bd(%[[X:.*]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB2:.*]]
// CHECK: ^[[BB2]]:
// CHECK: aie.dma_bd(%[[X]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB3:.*]]
// CHECK: ^[[BB3]]:
// CHECK: aie.dma_bd(%[[X]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB]]

air.channel @in [1]
air.channel @rows [1, 1]
func.func @one_row_thrice(%arg0: memref<*xf32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%x=%arg0) : memref<*xf32> {
    %c0 = arith.constant 0 : index
    %p0 = air.channel.put async @in[%c0] (%x[] [] []) : (memref<*xf32>)
    %1 = air.segment @seg async {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %c8192 = arith.constant 8192 : index
      %tx, %lx = air.execute -> (memref<8192xf32, 1>) {
        %al = memref.alloc() : memref<8192xf32, 1>
        air.execute_terminator %al : memref<8192xf32, 1>
      }
      %gx = air.channel.get async [%tx] @in[%c0_s] (%lx[] [] []) : (memref<8192xf32, 1>)
      %s = scf.for %i = %c0_s to %c8192 step %c1024 iter_args(%t = %gx) -> (!air.async.token) {
        %a = air.channel.put async [%t] @rows[] (%lx[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
        %b = air.channel.put async [%t] @rows[] (%lx[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
        %c = air.channel.put async [%t] @rows[] (%lx[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
        %w = air.wait_all async [%a, %b, %c]
        scf.yield %w : !air.async.token
      }
      %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1024_h = arith.constant 1024 : index
        %c8192_h = arith.constant 8192 : index
        %t1, %bx = air.execute -> (memref<1024xf32, 2>) {
          %al = memref.alloc() : memref<1024xf32, 2>
          air.execute_terminator %al : memref<1024xf32, 2>
        }
        %t2, %by = air.execute -> (memref<1024xf32, 2>) {
          %al = memref.alloc() : memref<1024xf32, 2>
          air.execute_terminator %al : memref<1024xf32, 2>
        }
        %t3, %bz = air.execute -> (memref<1024xf32, 2>) {
          %al = memref.alloc() : memref<1024xf32, 2>
          air.execute_terminator %al : memref<1024xf32, 2>
        }
        %l = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t3) -> (!air.async.token) {
          %g1 = air.channel.get async [%t] @rows[%hx, %hy] (%bx[] [] []) : (memref<1024xf32, 2>)
          %g2 = air.channel.get async [%t] @rows[%hx, %hy] (%by[] [] []) : (memref<1024xf32, 2>)
          %g3 = air.channel.get async [%t] @rows[%hx, %hy] (%bz[] [] []) : (memref<1024xf32, 2>)
          %w = air.wait_all async [%g1, %g2, %g3]
          scf.yield %w : !air.async.token
        }
      }
    }
  }
  return
}
