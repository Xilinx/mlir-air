//===- read_write_back_in_loop.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dependency -air-dma-to-channel | FileCheck %s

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

// -----

// The herd is given the buffer twice, once to read and once to write back: one
// buffer all the same, so the put and the get share one loop.

// CHECK-LABEL: func.func @same_buffer_twice
// CHECK: scf.parallel (%[[X:.*]], %[[Y:.*]]) = {{.*}} to (%c2{{.*}}, %c1{{.*}})
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[PUT:.*]] = air.channel.put async [%[[CARRY]]] @{{.*}}[%[[X]], %[[Y]]]
// CHECK: air.channel.get async [%[[PUT]], %[[CARRY]]] @{{.*}}[%[[X]], %[[Y]]]

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @same_buffer_twice(%c: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%sx = %c1) args(%lc = %c) : memref<64xi32> {
    air.segment @seg args(%sc = %lc) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      air.herd @herd tile (%tx, %ty) in (%nx = %c2, %ny = %c1_0) args(%hr = %sc, %hw = %sc) : memref<64xi32>, memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_1 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %one = arith.constant 1 : i32
        scf.for %k = %c0 to %c2_1 step %c1_1 {
          %base = arith.muli %tx, %c32 : index
          %kk = arith.muli %k, %c16 : index
          %off = arith.addi %base, %kk : index
          %buf = memref.alloc() : memref<16xi32, 2>
          air.dma_memcpy_nd (%buf[] [] [], %hr[%off] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
          linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%buf : memref<16xi32, 2>) {
          ^bb0(%x: i32):
            %y = arith.addi %x, %one : i32
            linalg.yield %y : i32
          }
          air.dma_memcpy_nd (%hw[%off] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          memref.dealloc %buf : memref<16xi32, 2>
        }
      }
    }
  }
  return
}

// -----

// The read is guarded: only tile (0, 0) takes it, while both tiles write back.
// Hoisted together the two would share the read's domain and tile (1, 0)'s
// write-back would have no get, so they are hoisted one by one, each over its
// own domain.

// CHECK-LABEL: func.func @guarded_read
// CHECK: scf.parallel {{.*}} to (%c1{{.*}}, %c1{{.*}})
// CHECK: air.channel.put async
// CHECK: scf.parallel {{.*}} to (%c2{{.*}}, %c1{{.*}})
// CHECK: air.channel.get async

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @guarded_read(%c: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx) in (%sx = %c1) args(%lc = %c) : memref<64xi32> {
    air.segment @seg args(%sc = %lc) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      air.herd @herd tile (%tx, %ty) in (%nx = %c2, %ny = %c1_0) args(%hc = %sc) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_1 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %one = arith.constant 1 : i32
        scf.for %k = %c0 to %c2_1 step %c1_1 {
          %base = arith.muli %tx, %c32 : index
          %kk = arith.muli %k, %c16 : index
          %off = arith.addi %base, %kk : index
          %buf = memref.alloc() : memref<16xi32, 2>
          affine.if #set()[%tx, %ty] {
            air.dma_memcpy_nd (%buf[] [] [], %hc[%off] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
          }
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
