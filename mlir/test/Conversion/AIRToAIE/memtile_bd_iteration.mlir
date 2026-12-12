//===- memtile_bd_iteration.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --pass-pipeline="builtin.module(air-opt-memtile-dma-bds{device=npu2},air-to-aie{row-offset=2 col-offset=0 device=npu2 emit-while-loop=true})" | FileCheck %s

// A memtile sends three rows to a core a block at a time, a block of each in
// turn (x[0], y[0], z[0], x[1], ...), the core running its herd's body twice
// in one dispatch (a launch of two iterations): the channel chains its
// transfers in one circular chain. Each row's eight blocks are one BD, its
// address advancing a block on each run and wrapping after the row (an
// objectFifo's deep pool does so): three BDs, not twenty-four.

// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, {{.*}}, ^[[BB:.*]], ^
// CHECK: ^[[BB]]:
// CHECK: aie.dma_bd(%[[X:.*]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB2:.*]]
// CHECK: ^[[BB2]]:
// CHECK: aie.dma_bd(%[[Y:.*]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB3:.*]]
// CHECK: ^[[BB3]]:
// CHECK: aie.dma_bd(%[[Z:.*]] : memref<8192xf32, 1> offset = 0 len = 1024) {iteration = #aie.bd_iteration<size = 8, stride = 1024, current = 0>
// CHECK: aie.next_bd ^[[BB]]

air.channel @in [1]
air.channel @rows [1, 1]
func.func @three_rows(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: memref<*xf32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%x=%arg0, %y=%arg1, %z=%arg2) : memref<*xf32>, memref<*xf32>, memref<*xf32> {
    %c0 = arith.constant 0 : index
    %p0 = air.channel.put async @in[%c0] (%x[] [] []) : (memref<*xf32>)
    %p1 = air.channel.put async [%p0] @in[%c0] (%y[] [] []) : (memref<*xf32>)
    %p2 = air.channel.put async [%p1] @in[%c0] (%z[] [] []) : (memref<*xf32>)
    %1 = air.segment @seg async {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %c8192 = arith.constant 8192 : index
      %tx, %lx = air.execute -> (memref<8192xf32, 1>) {
        %al = memref.alloc() : memref<8192xf32, 1>
        air.execute_terminator %al : memref<8192xf32, 1>
      }
      %ty, %ly = air.execute -> (memref<8192xf32, 1>) {
        %al = memref.alloc() : memref<8192xf32, 1>
        air.execute_terminator %al : memref<8192xf32, 1>
      }
      %tz, %lz = air.execute -> (memref<8192xf32, 1>) {
        %al = memref.alloc() : memref<8192xf32, 1>
        air.execute_terminator %al : memref<8192xf32, 1>
      }
      %gx = air.channel.get async [%tx] @in[%c0_s] (%lx[] [] []) : (memref<8192xf32, 1>)
      %gy = air.channel.get async [%ty, %gx] @in[%c0_s] (%ly[] [] []) : (memref<8192xf32, 1>)
      %gz = air.channel.get async [%tz, %gy] @in[%c0_s] (%lz[] [] []) : (memref<8192xf32, 1>)
      %s = scf.for %i = %c0_s to %c8192 step %c1024 iter_args(%t = %gz) -> (!air.async.token) {
        %a = air.channel.put async [%t] @rows[] (%lx[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
        %b = air.channel.put async [%t] @rows[] (%ly[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
        %c = air.channel.put async [%t] @rows[] (%lz[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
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
