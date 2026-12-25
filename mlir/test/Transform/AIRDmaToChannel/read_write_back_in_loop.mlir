//===- read_write_back_in_loop.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency -air-dma-to-channel | FileCheck %s

// A herd reads its tile of an L3 buffer and writes it back in every trip of a
// loop. On the host side the put of the tile and the get of the result share
// one loop: the get waits for the put of its trip, and the next trip's put for
// the get. In two loops, one waiting for the whole other, the get loop would
// wait for every put while the herd needs the first get before it takes the
// second put: a deadlock.

// CHECK-LABEL: func.func @accumulate_in_l3
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[PUT:.*]] = air.channel.put async [%[[CARRY]]] @[[IN:channel_[0-9]+]]
// CHECK: %[[GET:.*]] = air.channel.get async [%[[PUT]], %[[CARRY]]] @[[OUT:channel_[0-9]+]]
// CHECK: %[[BOTH:.*]] = air.wait_all async [%[[PUT]], %[[GET]]]
// CHECK: scf.yield %[[BOTH]]
// CHECK: air.segment
// CHECK: air.herd
// CHECK: air.channel.get async {{.*}}@[[IN]]
// CHECK: air.channel.put async {{.*}}@[[OUT]]

func.func @accumulate_in_l3(%c: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%sx = %c1) args(%lc = %c) : memref<64xi32> {
    air.segment @seg args(%sc = %lc) : memref<64xi32> {
      %c1_0 = arith.constant 1 : index
      air.herd @herd tile (%tx, %ty) in (%nx = %c1_0, %ny = %c1_0) args(%hc = %sc) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c16 = arith.constant 16 : index
        %one = arith.constant 1 : i32
        scf.for %k = %c0 to %c4 step %c1_1 {
          %off = arith.muli %k, %c16 : index
          %buf = memref.alloc() : memref<16xi32, 2>
          air.dma_memcpy_nd (%buf[] [] [], %hc[%off] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
          linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%buf : memref<16xi32, 2>) {
          ^bb0(%x: i32):
            %y = arith.addi %x, %one : i32
            linalg.yield %y : i32
          }
          air.dma_memcpy_nd (%hc[%off] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          memref.dealloc %buf : memref<16xi32, 2>
        }
      }
    }
  }
  return
}
