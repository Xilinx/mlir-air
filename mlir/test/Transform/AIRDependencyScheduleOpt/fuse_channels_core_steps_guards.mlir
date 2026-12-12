//===- fuse_channels_core_steps_guards.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -split-input-file | FileCheck %s
// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -canonicalize -split-input-file | FileCheck %s --check-prefix=CANON

// The memtile's end of channels a core takes in several steps, rebuilt as
// the core's program (see fuse_channels_core_steps.mlir): what the rebuilt
// nests keep of the memtile's.

// Three passes over x and y, a block of each a trip; the third pass's x
// blocks are padded, into a larger buffer. Its nest is not alike the other
// two: those fold into a loop of two trips, and the third keeps its padding.

// CHECK-LABEL: func.func @padded_third_pass
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C2]] step
// CHECK-NEXT: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@a_x[]
// CHECK-NOT: pad_after
// CHECK-NEXT: air.channel.put {{.*}}@a_x[]
// CHECK-NOT: pad_after
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@a_x[] {{.*}}pad_after = array<i32: 4>
// CHECK-NEXT: air.channel.put {{.*}}@a_x[]
// CHECK-NOT: air.channel.put
// CHECK: air.herd

module {
  air.channel @a_x [1, 1]
  air.channel @a_y [1, 1]
  air.channel @b_x [1, 1]
  air.channel @b_y [1, 1]
  air.channel @c_x [1, 1]
  air.channel @c_y [1, 1]
  func.func @padded_third_pass() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %tx, %x = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %ty, %y = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %p1 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @a_x[] (%x[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @a_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @b_x[] (%x[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @b_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p5 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @c_x[] (%x[%i] [%c16] [%c1_s]) {pad_before = array<i32: 0>, pad_after = array<i32: 4>} : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p6 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @c_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c16_h = arith.constant 16 : index
          %c64_h = arith.constant 64 : index
          %t1, %bx = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %t2, %by = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %t3, %bp = air.execute -> (memref<20xi32, 2>) {
            %a = memref.alloc() : memref<20xi32, 2>
            air.execute_terminator %a : memref<20xi32, 2>
          }
          %la = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %t2) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @a_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
            %g2 = air.channel.get async [%g1] @a_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
          %lb = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %la) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @b_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
            %g2 = air.channel.get async [%g1] @b_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
          %lc = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %lb) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @c_x[%hx, %hy] (%bp[] [] []) : (memref<20xi32, 2>)
            %g2 = air.channel.get async [%g1] @c_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// A pass over y and x, then two passes over x and y. The two alike fold into
// a loop of two trips, after the first: the loop is marked as ordered, so
// dependency canonicalization keeps the order through its init (see
// canonicalize_channel_fifo_order_dep.mlir).

// CHECK-LABEL: func.func @distinct_then_alike
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[FIRST:.*]] = scf.for
// CHECK: %[[INIT:.*]] = air.wait_all async [{{.*}}%[[FIRST]]{{.*}}]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C2]] step %{{.*}} iter_args(%{{.*}} = %[[INIT]])
// CHECK: } {air.channel_order}
// CHECK: air.herd

// CANON-LABEL: func.func @distinct_then_alike
// CANON: %[[FIRST:.*]] = scf.for
// CANON: %[[INIT:.*]] = air.wait_all async [{{.*}}%[[FIRST]]{{.*}}]
// CANON: scf.for %{{.*}} iter_args(%{{.*}} = %[[INIT]])
// CANON: air.herd

module {
  air.channel @a_y [1, 1]
  air.channel @a_x [1, 1]
  air.channel @b_x [1, 1]
  air.channel @b_y [1, 1]
  air.channel @c_x [1, 1]
  air.channel @c_y [1, 1]
  func.func @distinct_then_alike() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %tx, %x = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %ty, %y = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %p1 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @a_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @a_x[] (%x[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @b_x[] (%x[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @b_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p5 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @c_x[] (%x[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %p6 = scf.for %i = %c0 to %c64 step %c16 iter_args(%t = %ty) -> (!air.async.token) {
          %p = air.channel.put async [%t] @c_y[] (%y[%i] [%c16] [%c1_s]) : (memref<64xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c16_h = arith.constant 16 : index
          %c64_h = arith.constant 64 : index
          %t1, %bx = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %t2, %by = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %la = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %t2) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @a_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            %g2 = air.channel.get async [%g1] @a_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
          %lb = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %la) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @b_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
            %g2 = air.channel.get async [%g1] @b_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
          %lc = scf.for %i = %c0_h to %c64_h step %c16_h iter_args(%t = %lb) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @c_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
            %g2 = air.channel.get async [%g1] @c_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
            scf.yield %g2 : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// Two passes over x and y; the memtile's nest for b_y carries its offset in
// its inner loop besides its token. A rebuilt nest carries a token only, so
// that nest is kept as it is.

// CHECK-LABEL: func.func @carried_offset
// CHECK: iter_args(%{{.*}} = %{{.*}}, %{{.*}} = %{{.*}}) -> (!air.async.token, index)
// CHECK: air.herd

module {
  air.channel @a_x [1, 1]
  air.channel @a_y [1, 1]
  air.channel @b_x [1, 1]
  air.channel @b_y [1, 1]
  func.func @carried_offset() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %tx, %x = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %ty, %y = air.execute -> (memref<64xi32, 1>) {
          %a = memref.alloc() : memref<64xi32, 1>
          air.execute_terminator %a : memref<64xi32, 1>
        }
        %p1 = scf.for %i = %c0 to %c2 step %c1_s iter_args(%t = %tx) -> (!air.async.token) {
          %r = scf.for %j = %c0 to %c32 step %c16 iter_args(%tt = %t) -> (!air.async.token) {
            %p = air.channel.put async [%tt] @a_x[] (%x[%j] [%c16] [%c1_s]) : (memref<64xi32, 1>)
            scf.yield %p : !air.async.token
          }
          scf.yield %r : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c2 step %c1_s iter_args(%t = %ty) -> (!air.async.token) {
          %r = scf.for %j = %c0 to %c32 step %c16 iter_args(%tt = %t) -> (!air.async.token) {
            %p = air.channel.put async [%tt] @a_y[] (%y[%j] [%c16] [%c1_s]) : (memref<64xi32, 1>)
            scf.yield %p : !air.async.token
          }
          scf.yield %r : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c2 step %c1_s iter_args(%t = %tx) -> (!air.async.token) {
          %r = scf.for %j = %c0 to %c32 step %c16 iter_args(%tt = %t) -> (!air.async.token) {
            %p = air.channel.put async [%tt] @b_x[] (%x[%j] [%c16] [%c1_s]) : (memref<64xi32, 1>)
            scf.yield %p : !air.async.token
          }
          scf.yield %r : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c2 step %c1_s iter_args(%t = %ty) -> (!air.async.token) {
          %r:2 = scf.for %j = %c0 to %c32 step %c16 iter_args(%tt = %t, %off = %c32) -> (!air.async.token, index) {
            %p = air.channel.put async [%tt] @b_y[] (%y[%off] [%c16] [%c1_s]) : (memref<64xi32, 1>)
            %n = arith.addi %off, %c16 : index
            scf.yield %p, %n : !air.async.token, index
          }
          scf.yield %r#0 : !air.async.token
        }
        %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c16_h = arith.constant 16 : index
          %c32_h = arith.constant 32 : index
          %t1, %bx = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %t2, %by = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %la = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%t = %t2) -> (!air.async.token) {
            %r = scf.for %j = %c0_h to %c32_h step %c16_h iter_args(%tt = %t) -> (!air.async.token) {
              %g1 = air.channel.get async [%tt] @a_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
              %g2 = air.channel.get async [%g1] @a_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
              scf.yield %g2 : !air.async.token
            }
            scf.yield %r : !air.async.token
          }
          %lb = scf.for %i = %c0_h to %c2_h step %c1_h iter_args(%t = %la) -> (!air.async.token) {
            %r = scf.for %j = %c0_h to %c32_h step %c16_h iter_args(%tt = %t) -> (!air.async.token) {
              %g1 = air.channel.get async [%tt] @b_x[%hx, %hy] (%bx[] [] []) : (memref<16xi32, 2>)
              %g2 = air.channel.get async [%g1] @b_y[%hx, %hy] (%by[] [] []) : (memref<16xi32, 2>)
              scf.yield %g2 : !air.async.token
            }
            scf.yield %r : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The memtile fills x from L3, puts blocks of it on a_x and, after that,
// blocks twice the size on b_x. The core takes b_x's first, in a loop not
// waiting for the one taking a_x's. The memtile's nests are rebuilt in the
// core's order, b_x's first: it waits for the fill, which it waited for
// through a_x's nest before.

// CHECK-LABEL: func.func @prerequisite_through_erased_nest
// CHECK: %[[FILL:.*]] = air.channel.get async{{.*}}@chan_in
// CHECK-NEXT: scf.for %{{.*}} iter_args(%{{.*}} = %[[FILL]])
// CHECK-NEXT: air.channel.put {{.*}}@a_x[] (%{{.*}}[%{{.*}}] [%c32]
// CHECK: air.herd

module {
  air.channel @chan_in [1, 1]
  air.channel @a_x [1, 1]
  air.channel @b_x [1, 1]
  func.func @prerequisite_through_erased_nest(%arg0: memref<128xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%l3buf=%arg0) : memref<128xi32> {
      %in = air.channel.put async @chan_in[] (%l3buf[] [] []) : (memref<128xi32>)
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %c128 = arith.constant 128 : index
        %tx, %x = air.execute -> (memref<128xi32, 1>) {
          %a = memref.alloc() : memref<128xi32, 1>
          air.execute_terminator %a : memref<128xi32, 1>
        }
        %fill = air.channel.get async [%tx] @chan_in[] (%x[] [] []) : (memref<128xi32, 1>)
        %pa = scf.for %i = %c0 to %c128 step %c32 iter_args(%t = %fill) -> (!air.async.token) {
          %p = air.channel.put async [%t] @a_x[] (%x[%i] [%c16] [%c1_s]) : (memref<128xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %pb = scf.for %i = %c0 to %c128 step %c32 iter_args(%t = %pa) -> (!air.async.token) {
          %p = air.channel.put async [%t] @b_x[] (%x[%i] [%c32] [%c1_s]) : (memref<128xi32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%hx, %hy) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c32_h = arith.constant 32 : index
          %c128_h = arith.constant 128 : index
          %tb, %b = air.execute -> (memref<32xi32, 2>) {
            %a = memref.alloc() : memref<32xi32, 2>
            air.execute_terminator %a : memref<32xi32, 2>
          }
          %ta, %a16 = air.execute -> (memref<16xi32, 2>) {
            %a = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %a : memref<16xi32, 2>
          }
          %gb = scf.for %i = %c0_h to %c128_h step %c32_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @b_x[%hx, %hy] (%b[] [] []) : (memref<32xi32, 2>)
            scf.yield %g : !air.async.token
          }
          %ga = scf.for %i = %c0_h to %c128_h step %c32_h iter_args(%t = %ta) -> (!air.async.token) {
            %g = air.channel.get async [%t] @a_x[%hx, %hy] (%a16[] [] []) : (memref<16xi32, 2>)
            scf.yield %g : !air.async.token
          }
        }
      }
    }
    return
  }
}
