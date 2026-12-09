//===- tile_rerun_packet_rings.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 emit-while-loop=true" | FileCheck %s

// A core sends a row from one L1 buffer in one loop and another row from
// another in the next, each a packet flow to DDR, running its herd's body twice
// in one dispatch (a launch of two iterations): each of its DMA channels chains
// its transfers in one circular chain. On one MM2S channel, the chain would
// take the sixteen blocks in turn (no shorter period); each on its own, a
// chain of one BD.

// CHECK: aie.mem(%{{.*}}tile_0_2)
// CHECK-DAG: aie.dma_start(MM2S, 0
// CHECK-DAG: aie.dma_start(MM2S, 1

air.channel @outA [1, 1] {channel_type = "npu_dma_packet"}
air.channel @outB [1, 1] {channel_type = "npu_dma_packet"}
func.func @two_rows_out(%arg0: memref<*xf32>, %arg1: memref<*xf32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = air.launch async (%a0, %a1) in (%a2=%c2, %a3=%c1) args(%ra=%arg0, %rb=%arg1) : memref<*xf32>, memref<*xf32> {
    %c0 = arith.constant 0 : index
    %c1_l = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %c8192 = arith.constant 8192 : index
    %ga = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %c0) -> (index) {
      air.channel.get @outA[%c0, %c0] (%ra[%i] [%c1024] [%c1_l]) : (memref<*xf32>)
      scf.yield %t : index
    }
    %gb = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %c0) -> (index) {
      air.channel.get @outB[%c0, %c0] (%rb[%i] [%c1024] [%c1_l]) : (memref<*xf32>)
      scf.yield %t : index
    }
    %1 = air.segment @seg async {
      %c1_s = arith.constant 1 : index
      %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1024_h = arith.constant 1024 : index
        %c8192_h = arith.constant 8192 : index
        %cz = arith.constant 0.0 : f32
        %t1, %ba = air.execute -> (memref<1024xf32, 2>) {
          %al = memref.alloc() : memref<1024xf32, 2>
          air.execute_terminator %al : memref<1024xf32, 2>
        }
        %t2, %bb = air.execute -> (memref<1024xf32, 2>) {
          %al = memref.alloc() : memref<1024xf32, 2>
          air.execute_terminator %al : memref<1024xf32, 2>
        }
        %pa = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t1) -> (!air.async.token) {
          memref.store %cz, %ba[%c0_h] : memref<1024xf32, 2>
          %p = air.channel.put async [%t] @outA[%tx, %ty] (%ba[] [] []) : (memref<1024xf32, 2>)
          scf.yield %p : !air.async.token
        }
        %pb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %pa) -> (!air.async.token) {
          memref.store %cz, %bb[%c0_h] : memref<1024xf32, 2>
          %p = air.channel.put async [%t] @outB[%tx, %ty] (%bb[] [] []) : (memref<1024xf32, 2>)
          scf.yield %p : !air.async.token
        }
      }
    }
  }
  return
}
