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
// They are hoisted together over the herd's whole domain, the read keeping its
// guard as an scf.if on the hoisted induction variables, and the write-back
// waits for the guard: trip by trip, as in the herd. (Hoisted one by one, the
// loop of write-backs would wait for the whole loop of reads: a deadlock.)

// CHECK-LABEL: func.func @guarded_read
// CHECK: scf.parallel (%[[X:.*]], %[[Y:.*]]) = {{.*}} to (%c2{{.*}}, %c1{{.*}})
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[IN0:.*]] = arith.cmpi eq, %[[X]],
// CHECK: %[[IN1:.*]] = arith.cmpi eq, %[[Y]],
// CHECK: %[[IN:.*]] = arith.andi %[[IN0]], %[[IN1]]
// CHECK: %[[GUARD:.*]] = scf.if %[[IN]] -> (!air.async.token)
// CHECK: air.channel.put async [%[[CARRY]]]
// CHECK: } else {
// CHECK: air.channel.get async [%[[GUARD]], %[[CARRY]]]
// CHECK-NOT: scf.parallel
// CHECK: air.segment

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

// -----

// The write-back comes first and the read is guarded: the read, under the
// cloned guard, waits for the write-back before it, outside the guard.

// CHECK-LABEL: func.func @write_back_then_guarded_read
// CHECK: scf.parallel
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[WB:.*]] = air.channel.get async [%[[CARRY]]]
// CHECK: scf.if
// CHECK: air.channel.put async [%[[WB]], %[[CARRY]]]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @write_back_then_guarded_read(%c: memref<64xi32>) {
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
          linalg.fill ins(%one : i32) outs(%buf : memref<16xi32, 2>)
          air.dma_memcpy_nd (%hc[%off] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          affine.if #set()[%tx, %ty] {
            air.dma_memcpy_nd (%buf[] [] [], %hc[%off] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
          }
          linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%buf : memref<16xi32, 2>) {
          ^bb0(%x: i32):
            %y = arith.addi %x, %one : i32
            linalg.yield %y : i32
          }
          memref.dealloc %buf : memref<16xi32, 2>
        }
      }
    }
  }
  return
}

// -----

// As @accumulate_in_l3, with a read of the buffer before the loop. The read
// outside the loop is hoisted on its own, and the loop's read and write-back
// stay together.

// CHECK-LABEL: func.func @read_before_loop
// CHECK: air.channel.put async {{.*}}@[[PRE:channel_[0-9]+]]
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[PUT:.*]] = air.channel.put async [%[[CARRY]]] @[[IN:channel_[0-9]+]]
// CHECK: %[[GET:.*]] = air.channel.get async [%[[PUT]], %[[CARRY]]] @[[OUT:channel_[0-9]+]]
// CHECK: air.segment

func.func @read_before_loop(%c: memref<64xi32>) {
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
        %pre = memref.alloc() : memref<16xi32, 2>
        air.dma_memcpy_nd (%pre[] [] [], %hc[%c0] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
        memref.dealloc %pre : memref<16xi32, 2>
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

// Two buffers read and written back in one loop through two slots of a
// bundle each way. The write-back of %b comes between the read and the
// write-back of %a, on another slot of the same channel: it is a FIFO of its
// own, so %a's read and write-back still stay together.

// CHECK-LABEL: func.func @bundle_slots
// CHECK: scf.for {{.*}} iter_args(%[[CA:.*]] = %{{.*}})
// CHECK: %[[PA:.*]] = air.channel.put async [%[[CA]]] @in[%c0{{.*}}]
// CHECK: air.channel.get async [%[[PA]], %[[CA]]] @out[%c0{{.*}}]
// CHECK: air.segment

module {
  air.channel @in [2]
  air.channel @out [2]
  func.func @bundle_slots(%a: memref<64xi32>, %b: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx) in (%sx = %c1) args(%la = %a, %lb = %b) : memref<64xi32>, memref<64xi32> {
      air.segment @seg args(%sa = %la, %sb = %lb) : memref<64xi32>, memref<64xi32> {
        %c1_0 = arith.constant 1 : index
        air.herd @herd tile (%tx, %ty) in (%nx = %c1_0, %ny = %c1_0) args(%ha = %sa, %hb = %sb) : memref<64xi32>, memref<64xi32> {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c16 = arith.constant 16 : index
          scf.for %k = %c0 to %c4 step %c1_1 {
            %off = arith.muli %k, %c16 : index
            %bufa = memref.alloc() : memref<16xi32, 2>
            %bufb = memref.alloc() : memref<16xi32, 2>
            air.channel.put @in[%c0] (%ha[%off] [%c16] [%c1_1]) : (memref<64xi32>)
            air.channel.get @in[%c0] (%bufa[] [] []) : (memref<16xi32, 2>)
            air.channel.put @in[%c1_1] (%hb[%off] [%c16] [%c1_1]) : (memref<64xi32>)
            air.channel.get @in[%c1_1] (%bufb[] [] []) : (memref<16xi32, 2>)
            air.channel.put @out[%c1_1] (%bufb[] [] []) : (memref<16xi32, 2>)
            air.channel.get @out[%c1_1] (%hb[%off] [%c16] [%c1_1]) : (memref<64xi32>)
            air.channel.put @out[%c0] (%bufa[] [] []) : (memref<16xi32, 2>)
            air.channel.get @out[%c0] (%ha[%off] [%c16] [%c1_1]) : (memref<64xi32>)
            memref.dealloc %bufa : memref<16xi32, 2>
            memref.dealloc %bufb : memref<16xi32, 2>
          }
        }
      }
    }
    return
  }
}
