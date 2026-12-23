//===- air_memtile_bd_pool_rebalance.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="device=npu2 row-offset=2 col-offset=0" | FileCheck %s

// An L2 buffer filled 24 times per run, fill i read i + 1 times, takes a BD per
// fill on its S2MM channel 0. Its MM2S channel, the lowest free one, is 0 as
// well, in the same BD pool (24 BDs on a memtile): 25 BDs. The MM2S channel
// moves to channel 1, in the other pool, and its flow with it.

// CHECK-LABEL: aie.device
// CHECK: aie.flow(%[[MT:.*]], DMA : 1, %{{.*}}, DMA : 0)
// CHECK: aie.memtile_dma(%[[MT]])
// CHECK: aie.dma_start(MM2S, 1
// CHECK: aie.dma_bd
// CHECK-NOT: aie.dma_bd
// CHECK: aie.dma_start(S2MM, 0
// CHECK-COUNT-24: aie.dma_bd
// CHECK-NOT: aie.dma_bd
// CHECK: aie.shim_dma_allocation

module {
  air.channel @in [1, 1]
  air.channel @toCore [1, 1]
  func.func @fills(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<64xi32> {
      %c0_l = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c24 = arith.constant 24 : index
      scf.for %i = %c0_l to %c24 step %c1_l {
        air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      }
      air.segment @seg {
        %c0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %k3 = arith.constant 3 : index
        %k4 = arith.constant 4 : index
        %k5 = arith.constant 5 : index
        %k6 = arith.constant 6 : index
        %k7 = arith.constant 7 : index
        %k8 = arith.constant 8 : index
        %k9 = arith.constant 9 : index
        %k10 = arith.constant 10 : index
        %k11 = arith.constant 11 : index
        %k12 = arith.constant 12 : index
        %k13 = arith.constant 13 : index
        %k14 = arith.constant 14 : index
        %k15 = arith.constant 15 : index
        %k16 = arith.constant 16 : index
        %k17 = arith.constant 17 : index
        %k18 = arith.constant 18 : index
        %k19 = arith.constant 19 : index
        %k20 = arith.constant 20 : index
        %k21 = arith.constant 21 : index
        %k22 = arith.constant 22 : index
        %k23 = arith.constant 23 : index
        %k24 = arith.constant 24 : index
        %l2 = memref.alloc() : memref<64xi32, 1>
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j1 = %c0 to %k1 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j2 = %c0 to %k2 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j3 = %c0 to %k3 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j4 = %c0 to %k4 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j5 = %c0 to %k5 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j6 = %c0 to %k6 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j7 = %c0 to %k7 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j8 = %c0 to %k8 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j9 = %c0 to %k9 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j10 = %c0 to %k10 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j11 = %c0 to %k11 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j12 = %c0 to %k12 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j13 = %c0 to %k13 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j14 = %c0 to %k14 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j15 = %c0 to %k15 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j16 = %c0 to %k16 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j17 = %c0 to %k17 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j18 = %c0 to %k18 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j19 = %c0 to %k19 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j20 = %c0 to %k20 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j21 = %c0 to %k21 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j22 = %c0 to %k22 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j23 = %c0 to %k23 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.channel.get @in[] (%l2[] [] []) : (memref<64xi32, 1>)
        scf.for %j24 = %c0 to %k24 step %k1 {
          air.channel.put @toCore[] (%l2[] [] []) : (memref<64xi32, 1>)
        }
        air.herd @h tile (%x, %y) in (%sx=%k1, %sy=%k1) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c300 = arith.constant 300 : index
          %buf = memref.alloc() : memref<64xi32, 2>
          scf.for %j = %c0_h to %c300 step %c1_h {
            air.channel.get @toCore[%x, %y] (%buf[] [] []) : (memref<64xi32, 2>)
          }
          memref.dealloc %buf : memref<64xi32, 2>
        }
        memref.dealloc %l2 : memref<64xi32, 1>
      }
    }
    return
  }
}
