//===- fuse_channels_multiplexed_order.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1,L2,L3" -split-input-file | FileCheck %s

// A time-multiplexed channel must handle its transfers in the same order on
// both ends. In each case, S's buffers have 16 elements and A's 32, and the
// cores (where there are any) take A's buffer before S's.

// Two merges. The host channels merge first, into @s_in (declared first),
// which puts A's memtile transfers after S's in one loop. The core channels
// merge next, into @a_l1, since the cores take A first. The memtile has to
// send A's buffer first as well.

// CHECK-LABEL: @order_after_earlier_merge
// CHECK: air.segment
// CHECK: scf.for
// CHECK: air.channel.put async{{.*}} @[[CH:[a-z_0-9]+]][] {{.*}} : (memref<32xi32, 1>)
// CHECK: air.channel.put async{{.*}} @[[CH]][] {{.*}} : (memref<16xi32, 1>)
// CHECK: air.herd
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<32xi32, 2>)
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<16xi32, 2>)
module {
  air.channel @s_in [1, 1]
  air.channel @a_in [1, 1]
  air.channel @s_l1 [1, 1] {broadcast_shape = [1, 2]}
  air.channel @a_l1 [1, 1] {broadcast_shape = [1, 2]}
  func.func @order_after_earlier_merge(%in_a: memref<4096xi32>, %in_b: memref<4096xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%ln=%n, %la=%in_a, %lb=%in_b) : index, memref<4096xi32>, memref<4096xi32> {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %w0 = air.wait_all async
      %put_ab = scf.for %i = %c0 to %ln step %c1_l iter_args(%t = %w0) -> (!air.async.token) {
        %p = air.channel.put async [%t] @s_in[] (%lb[] [] []) : (memref<4096xi32>)
        %p2 = air.channel.put async [%p] @a_in[] (%la[] [] []) : (memref<4096xi32>)
        scf.yield %p2 : !air.async.token
      }
      %1 = air.segment @seg async args(%sn=%ln) : index {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
          %x = memref.alloc() : memref<32xi32, 1>
          air.execute_terminator %x : memref<32xi32, 1>
        }
        %tb2, %l2b = air.execute -> (memref<16xi32, 1>) {
          %x = memref.alloc() : memref<16xi32, 1>
          air.execute_terminator %x : memref<16xi32, 1>
        }
        %w = air.wait_all async [%ta2, %tb2]
        %loop_b = scf.for %i = %c0_s to %sn step %c1_s iter_args(%t = %w) -> (!air.async.token) {
          %g = air.channel.get async [%t] @s_in[] (%l2b[] [] []) : (memref<16xi32, 1>)
          %p = air.channel.put async [%g] @s_l1[] (%l2b[] [] []) {broadcast_set = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 1 >= 0)>} : (memref<16xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %loop_a = scf.for %i = %c0_s to %sn step %c1_s iter_args(%t = %w) -> (!air.async.token) {
          %g = air.channel.get async [%t] @a_in[] (%l2a[] [] []) : (memref<32xi32, 1>)
          %p = air.channel.put async [%g] @a_l1[] (%l2a[] [] []) {broadcast_set = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0, -s1 + 1 >= 0)>} : (memref<32xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c2_s) args(%hn=%sn) : index {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %ta, %bufa = air.execute -> (memref<32xi32, 2>) {
            %x = memref.alloc() : memref<32xi32, 2>
            air.execute_terminator %x : memref<32xi32, 2>
          }
          %tb, %bufb = air.execute -> (memref<16xi32, 2>) {
            %x = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %x : memref<16xi32, 2>
          }
          %wh = air.wait_all async [%ta, %tb]
          %g = scf.for %i = %c0_h to %hn step %c1_h iter_args(%t = %wh) -> (!air.async.token) {
            %ga = air.channel.get async [%t] @a_l1[%tx, %ty] (%bufa[] [] []) : (memref<32xi32, 2>)
            %gb = air.channel.get async [%ga] @s_l1[%tx, %ty] (%bufb[] [] []) : (memref<16xi32, 2>)
            scf.yield %gb : !air.async.token
          }
          %da = air.execute [%g] {
            memref.dealloc %bufa : memref<32xi32, 2>
          }
          %db = air.execute [%g] {
            memref.dealloc %bufb : memref<16xi32, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// One merge. The memtile sends S's buffer before A's from one loop, and the
// cores take A's first: the merged channel is @a_l1, and S's put moves after
// A's.

// CHECK-LABEL: @move_after
// CHECK: scf.for
// CHECK: air.channel.put async{{.*}} @[[CH:[a-z_0-9]+]][] {{.*}} : (memref<32xi32, 1>)
// CHECK: air.channel.put async{{.*}} @[[CH]][] {{.*}} : (memref<16xi32, 1>)
// CHECK: air.herd
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<32xi32, 2>)
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<16xi32, 2>)
module {
  air.channel @s_l1 [1, 1]
  air.channel @a_l1 [1, 1]
  func.func @move_after() {
    %c1 = arith.constant 1 : index
    %0 = air.segment @seg async {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %ts2, %l2s = air.execute -> (memref<16xi32, 1>) {
        %x = memref.alloc() : memref<16xi32, 1>
        air.execute_terminator %x : memref<16xi32, 1>
      }
      %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
        %x = memref.alloc() : memref<32xi32, 1>
        air.execute_terminator %x : memref<32xi32, 1>
      }
      %w = air.wait_all async [%ts2, %ta2]
      %l = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %w) -> (!air.async.token) {
        %ps = air.channel.put async [%t] @s_l1[] (%l2s[] [] []) : (memref<16xi32, 1>)
        %pa = air.channel.put async [%t] @a_l1[] (%l2a[] [] []) : (memref<32xi32, 1>)
        %y = air.wait_all async [%ps, %pa]
        scf.yield %y : !air.async.token
      }
      %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %ta, %bufa = air.execute -> (memref<32xi32, 2>) {
          %x = memref.alloc() : memref<32xi32, 2>
          air.execute_terminator %x : memref<32xi32, 2>
        }
        %ts, %bufs = air.execute -> (memref<16xi32, 2>) {
          %x = memref.alloc() : memref<16xi32, 2>
          air.execute_terminator %x : memref<16xi32, 2>
        }
        %wh = air.wait_all async [%ta, %ts]
        %g = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %wh) -> (!air.async.token) {
          %ga = air.channel.get async [%t] @a_l1[%tx, %ty] (%bufa[] [] []) : (memref<32xi32, 2>)
          %gs = air.channel.get async [%ga] @s_l1[%tx, %ty] (%bufs[] [] []) : (memref<16xi32, 2>)
          scf.yield %gs : !air.async.token
        }
        %d = air.execute [%g] {
          memref.dealloc %bufa : memref<32xi32, 2>
          memref.dealloc %bufs : memref<16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// As above, but A's put waits for S's. S's put still moves after A's, which
// then waits for what S's put waited for.

// CHECK-LABEL: @move_after_waiter
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: air.channel.put async [%[[T]]] @[[CH:[a-z_0-9]+]][] {{.*}} : (memref<32xi32, 1>)
// CHECK: air.channel.put async [%[[T]]] @[[CH]][] {{.*}} : (memref<16xi32, 1>)
// CHECK: air.herd
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<32xi32, 2>)
// CHECK: air.channel.get async{{.*}} @[[CH]][{{.*}}] {{.*}} : (memref<16xi32, 2>)
module {
  air.channel @s_l1 [1, 1]
  air.channel @a_l1 [1, 1]
  func.func @move_after_waiter() {
    %c1 = arith.constant 1 : index
    %0 = air.segment @seg async {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %ts2, %l2s = air.execute -> (memref<16xi32, 1>) {
        %x = memref.alloc() : memref<16xi32, 1>
        air.execute_terminator %x : memref<16xi32, 1>
      }
      %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
        %x = memref.alloc() : memref<32xi32, 1>
        air.execute_terminator %x : memref<32xi32, 1>
      }
      %w = air.wait_all async [%ts2, %ta2]
      %l = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %w) -> (!air.async.token) {
        %ps = air.channel.put async [%t] @s_l1[] (%l2s[] [] []) : (memref<16xi32, 1>)
        %pa = air.channel.put async [%ps] @a_l1[] (%l2a[] [] []) : (memref<32xi32, 1>)
        %y = air.wait_all async [%ps, %pa]
        scf.yield %y : !air.async.token
      }
      %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %ta, %bufa = air.execute -> (memref<32xi32, 2>) {
          %x = memref.alloc() : memref<32xi32, 2>
          air.execute_terminator %x : memref<32xi32, 2>
        }
        %ts, %bufs = air.execute -> (memref<16xi32, 2>) {
          %x = memref.alloc() : memref<16xi32, 2>
          air.execute_terminator %x : memref<16xi32, 2>
        }
        %wh = air.wait_all async [%ta, %ts]
        %g = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %wh) -> (!air.async.token) {
          %ga = air.channel.get async [%t] @a_l1[%tx, %ty] (%bufa[] [] []) : (memref<32xi32, 2>)
          %gs = air.channel.get async [%ga] @s_l1[%tx, %ty] (%bufs[] [] []) : (memref<16xi32, 2>)
          scf.yield %gs : !air.async.token
        }
        %d = air.execute [%g] {
          memref.dealloc %bufa : memref<32xi32, 2>
          memref.dealloc %bufs : memref<16xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// No cores. S's transfer comes before A's in one block on both ends: the
// channels merge as they are, S's first on both ends.

// CHECK-LABEL: @same_order_kept
// CHECK: air.launch
// CHECK: air.channel.put async{{.*}} @[[CH:[a-z_0-9]+]][] {{.*}} : (memref<16xi32>)
// CHECK: air.channel.put async{{.*}} @[[CH]][] {{.*}} : (memref<32xi32>)
// CHECK: air.segment
// CHECK: air.channel.get async{{.*}} @[[CH]][] {{.*}} : (memref<16xi32, 1>)
// CHECK: air.channel.get async{{.*}} @[[CH]][] {{.*}} : (memref<32xi32, 1>)
module {
  air.channel @a_in [1, 1]
  air.channel @s_in [1, 1]
  func.func @same_order_kept(%s: memref<16xi32>, %a: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%lx) in (%ls=%c1) args(%ls3=%s, %la3=%a) : memref<16xi32>, memref<32xi32> {
      %ps = air.channel.put async @s_in[] (%ls3[] [] []) : (memref<16xi32>)
      %pa = air.channel.put async [%ps] @a_in[] (%la3[] [] []) : (memref<32xi32>)
      %1 = air.segment @seg async {
        %ts2, %l2s = air.execute -> (memref<16xi32, 1>) {
          %x = memref.alloc() : memref<16xi32, 1>
          air.execute_terminator %x : memref<16xi32, 1>
        }
        %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
          %x = memref.alloc() : memref<32xi32, 1>
          air.execute_terminator %x : memref<32xi32, 1>
        }
        %gs = air.channel.get async [%ts2] @s_in[] (%l2s[] [] []) : (memref<16xi32, 1>)
        %ga = air.channel.get async [%ta2, %gs] @a_in[] (%l2a[] [] []) : (memref<32xi32, 1>)
      }
    }
    return
  }
}

// -----

// As @move_after, in a launch that keeps its host transfers in order
// (air.preserve_shim_dma_order). The memtile also takes the cores' output, C,
// between S's put and A's. Moving S's put after A's would pass C's get, so
// the channels are not merged.

// CHECK-LABEL: @ordered_no_move
// CHECK: scf.for
// CHECK: air.channel.put async{{.*}} @s_l1[] {{.*}} : (memref<16xi32, 1>)
// CHECK: air.channel.get async{{.*}} @c_l1[] {{.*}} : (memref<8xi32, 1>)
// CHECK: air.channel.put async{{.*}} @a_l1[] {{.*}} : (memref<32xi32, 1>)
// CHECK: air.herd
// CHECK: air.channel.get async{{.*}} @a_l1[{{.*}}] {{.*}} : (memref<32xi32, 2>)
// CHECK: air.channel.get async{{.*}} @s_l1[{{.*}}] {{.*}} : (memref<16xi32, 2>)
module {
  air.channel @s_l1 [1, 1]
  air.channel @c_l1 [1, 1]
  air.channel @a_l1 [1, 1]
  func.func @ordered_no_move() {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%lx) in (%ls=%c1) attributes {air.preserve_shim_dma_order} {
    %0 = air.segment @seg async {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %ts2, %l2s = air.execute -> (memref<16xi32, 1>) {
        %x = memref.alloc() : memref<16xi32, 1>
        air.execute_terminator %x : memref<16xi32, 1>
      }
      %ta2, %l2a = air.execute -> (memref<32xi32, 1>) {
        %x = memref.alloc() : memref<32xi32, 1>
        air.execute_terminator %x : memref<32xi32, 1>
      }
      %tc2, %l2c = air.execute -> (memref<8xi32, 1>) {
        %x = memref.alloc() : memref<8xi32, 1>
        air.execute_terminator %x : memref<8xi32, 1>
      }
      %w = air.wait_all async [%ts2, %ta2, %tc2]
      %l = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %w) -> (!air.async.token) {
        %ps = air.channel.put async [%t] @s_l1[] (%l2s[] [] []) : (memref<16xi32, 1>)
        %gc = air.channel.get async [%t] @c_l1[] (%l2c[] [] []) : (memref<8xi32, 1>)
        %pa = air.channel.put async [%t] @a_l1[] (%l2a[] [] []) : (memref<32xi32, 1>)
        %y = air.wait_all async [%ps, %gc, %pa]
        scf.yield %y : !air.async.token
      }
      %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %ta, %bufa = air.execute -> (memref<32xi32, 2>) {
          %x = memref.alloc() : memref<32xi32, 2>
          air.execute_terminator %x : memref<32xi32, 2>
        }
        %ts, %bufs = air.execute -> (memref<16xi32, 2>) {
          %x = memref.alloc() : memref<16xi32, 2>
          air.execute_terminator %x : memref<16xi32, 2>
        }
        %tc, %bufc = air.execute -> (memref<8xi32, 2>) {
          %x = memref.alloc() : memref<8xi32, 2>
          air.execute_terminator %x : memref<8xi32, 2>
        }
        %wh = air.wait_all async [%ta, %ts, %tc]
        %g = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %wh) -> (!air.async.token) {
          %ga = air.channel.get async [%t] @a_l1[%tx, %ty] (%bufa[] [] []) : (memref<32xi32, 2>)
          %gs = air.channel.get async [%ga] @s_l1[%tx, %ty] (%bufs[] [] []) : (memref<16xi32, 2>)
          %pc = air.channel.put async [%gs] @c_l1[%tx, %ty] (%bufc[] [] []) : (memref<8xi32, 2>)
          scf.yield %pc : !air.async.token
        }
        %d = air.execute [%g] {
          memref.dealloc %bufa : memref<32xi32, 2>
          memref.dealloc %bufs : memref<16xi32, 2>
          memref.dealloc %bufc : memref<8xi32, 2>
        }
      }
    }
    }
    return
  }
}
