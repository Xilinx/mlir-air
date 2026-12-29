//===- interleave_host_trips.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-interleave-host-trips | FileCheck %s

// Four cores, each running four trips: a nest feeding them (puts of A), then
// a nest draining them (gets of C). Kept in order, the host issues every
// feed before the first drain; a core blocked on draining its first trip
// never takes its second trip's feed. Interleaved, each trip feeds then
// drains, the cores still an scf.parallel inside the trip loop.

// CHECK-LABEL: func.func @feed_then_drain
// CHECK: %[[F:.*]] = air.wait_all async
// CHECK: %[[D:.*]] = air.wait_all async
// CHECK: %[[R:.*]]:2 = scf.for %[[T:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[A:.*]] = %[[F]], %[[B:.*]] = %[[D]])
// CHECK: %[[P:.*]] = scf.parallel (%[[C:.*]]) = {{.*}} init (%[[A]])
// CHECK: %[[W:.*]] = air.wait_all async [%[[A]]]
// CHECK: arith.index_cast %[[T]]
// CHECK: air.channel.put async [%[[W]]] @in[%[[C]]
// CHECK: %[[Q:.*]] = scf.parallel (%[[C2:.*]]) = {{.*}} init (%[[B]])
// CHECK: %[[W2:.*]] = air.wait_all async [%[[B]]]
// CHECK: air.channel.get async [%[[W2]]] @out[%[[C2]]
// CHECK: scf.yield %[[P]], %[[Q]]
// CHECK-NOT: scf.parallel

// Without air.preserve_shim_dma_order the runtime does not keep the order;
// left alone.
// CHECK-LABEL: func.func @not_in_order
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.put
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.get

// Feeds only, of two channels: a core takes a trip of each in turn, and the
// host, waiting for one channel's transfers to reuse their descriptors,
// would not get to the other's. Interleaved too.
// CHECK-LABEL: func.func @feeds_only
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@in
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@out

// Trips that differ in count: no trip of one nest is a trip of the other.
// CHECK-LABEL: func.func @other_trips
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.put
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.get

// The drain carries an integer from trip to trip, per core: one loop over
// the cores' trips cannot carry it.
// CHECK-LABEL: func.func @carried_integer
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.put
// CHECK: scf.parallel
// CHECK: scf.for {{.*}} -> (i32, !air.async.token)
// CHECK: air.channel.get

// A transfer between the two nests: moving the drain ahead of it would change
// that transfer's order too.
// CHECK-LABEL: func.func @transfer_between
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@in
// CHECK: air.channel.put{{.*}}@mid
// CHECK: scf.parallel
// CHECK: air.channel.get{{.*}}@out

// The first trip's feed waits on a transfer: run after the previous trip of
// another nest, it would no longer wait on it.
// CHECK-LABEL: func.func @first_trip_waits
// CHECK: air.channel.put{{.*}}@mid
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.put{{.*}}@in
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@out

// A drain whose trip yields the token it was given: still interleaved, the
// parallel reducing that token.
// CHECK-LABEL: func.func @yields_given_token
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@in
// CHECK: scf.parallel {{.*}} init (%[[B:[^)]*]])
// CHECK: %[[W:.*]] = air.wait_all async [%[[B]]]
// CHECK: air.channel.get async [%[[W]]]
// CHECK: scf.reduce(%[[W]] : !air.async.token)

// A store between the nests: moving the drain ahead of it is not left to
// this pass.
// CHECK-LABEL: func.func @store_between
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@in
// CHECK: memref.store
// CHECK: scf.parallel
// CHECK: air.channel.get{{.*}}@out

// A trip loop carrying no token: left alone.
// CHECK-LABEL: func.func @no_token_carried
// CHECK: scf.parallel
// CHECK: air.channel.put{{.*}}@in
// CHECK: scf.parallel
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@out

// Only waits between the nests (an scf.parallel of them, as aircc leaves):
// interleaved.
// CHECK-LABEL: func.func @waits_between
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@in
// CHECK: air.channel.get{{.*}}@out

// An index the drain computes from the launch's, between the nests: computed
// before the first instead, and the nests interleaved.
// CHECK-LABEL: func.func @index_between
// CHECK: %[[L:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@in
// CHECK: arith.addi %{{.*}}, %[[L]] : i32
// CHECK: air.channel.get{{.*}}@out

// One core (no scf.parallel): its trip loops alone. Two runs of nests, one
// for each loop the core runs one after another, a lone drain between them:
// each run interleaved on its own, the drain staying between. The second
// run's feed starts from the first run's token, which its loop starts from.
// CHECK-LABEL: func.func @one_core_runs
// CHECK: %[[R1:.*]]:2 = scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@in
// CHECK: air.channel.put{{.*}}@mid
// CHECK: air.channel.get{{.*}}@last
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[R1]]#0, %{{.*}} = %{{.*}}) -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@in
// CHECK: air.channel.get{{.*}}@out

// Two loops a core runs in turn, each over four trips, fed and drained on
// the same channels: the nests of each loop interleaved on their own, not
// the four as one (the second loop's first feed would come before the
// first loop's second).
// CHECK-LABEL: func.func @two_core_loops
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@w
// CHECK: air.channel.get{{.*}}@r
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@w
// CHECK: air.channel.get{{.*}}@r
// CHECK: air.segment

// A core loop holding each transfer twice (unrolled, as ping-pong does): its
// channels' host transfers all serve that loop, and the nests interleave.
// CHECK-LABEL: func.func @unrolled_core_loop
// CHECK: scf.for {{.*}} -> (!air.async.token, !air.async.token)
// CHECK: air.channel.put{{.*}}@w
// CHECK: air.channel.get{{.*}}@r
// CHECK: air.segment

// A wait the host blocks on between the nests: the drain is not moved ahead
// of it.
// CHECK-LABEL: func.func @blocking_wait_between
// CHECK: scf.for
// CHECK: air.channel.put{{.*}}@in
// CHECK: air.wait_all [%{{.*}}]
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@out

// Trip loops comparing unsigned: the loop made from them would compare
// signed, so they are left alone.
// CHECK-LABEL: func.func @unsigned_trips
// CHECK: scf.for unsigned
// CHECK: air.channel.put{{.*}}@in
// CHECK: scf.for unsigned
// CHECK: air.channel.get{{.*}}@out

// The drain's body waits on the token it starts from, made after the feed:
// moved ahead of it, the drain would read it before it is made.
// CHECK-LABEL: func.func @start_used_in_body
// CHECK: scf.for
// CHECK: air.channel.put{{.*}}@in
// CHECK: %[[Z:.*]] = air.wait_all async
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[Z]])
// CHECK: air.channel.get{{.*}}@out

module {
  air.channel @in [4, 1]
  air.channel @out [4, 1]
  air.channel @mid [1, 1]
  air.channel @last [1, 1]
  air.channel @w [1, 1]
  air.channel @r [1, 1]
  func.func @feed_then_drain(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @not_in_order(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @feeds_only(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cput = air.wait_all async
      %p_Cput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @other_trips(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @carried_integer(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r:2 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%k = %c0_i32, %a = %w) -> (i32, !air.async.token) : i32 {
          %ki = arith.index_cast %k : i32 to index
          %o = arith.addi %ki, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          %kn = arith.addi %k, %c4_i32 : i32
          scf.yield %kn, %t : i32, !air.async.token
        }
        scf.reduce(%r#1 : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @transfer_between(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %between = air.channel.put async @mid[] (%A[%c0] [%c64] [%c1]) : (memref<*xbf16>)
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @first_trip_waits(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %ready = air.channel.put async @mid[] (%A[%c0] [%c64] [%c1]) : (memref<*xbf16>)
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async [%ready]
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @yields_given_token(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %a : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @store_between(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %buf = memref.alloc() : memref<4xi32>
      memref.store %c0_i32, %buf[%c0] : memref<4xi32>
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @no_token_carried(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%w] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        }
        scf.reduce(%w : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @waits_between(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %c2_i32 = arith.constant 2 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_e = air.wait_all async
      %p_e = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_e) -> !air.async.token {
        %e = air.wait_all async
        scf.reduce(%e : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }


  func.func @index_between(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z_Aput = air.wait_all async
      %p_Aput = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Aput) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %ii = arith.index_cast %i : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.put async [%a] @in[%c, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
      %li = arith.index_cast %lx : index to i32
      %z_Cget = air.wait_all async
      %p_Cget = scf.parallel (%c) = (%c0) to (%c4) step (%c1) init (%z_Cget) -> !air.async.token {
        %w = air.wait_all async
        %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %w) -> (!air.async.token) : i32 {
          %s = arith.addi %i, %li : i32
          %ii = arith.index_cast %s : i32 to index
          %o = arith.addi %ii, %c : index
          %t = air.channel.get async [%a] @out[%c, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
          scf.yield %t : !air.async.token
        }
        scf.reduce(%r : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }

  func.func @one_core_runs(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f0 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @in[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z1 = air.wait_all async
      %f1 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @mid[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %g0 = air.channel.get async @last[%c0, %c0] (%C[%c0] [%c64] [%c1]) : (memref<*xbf16>)
      %f2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%a = %f0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @in[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z3 = air.wait_all async
      %d2 = scf.for %i = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%a = %z3) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @out[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
    }
    return
  }

  func.func @two_core_loops(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f1 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @w[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z1 = air.wait_all async
      %d1 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @r[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z2 = air.wait_all async
      %f2 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z2) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @w[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z3 = air.wait_all async
      %d2 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z3) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @r[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %s = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %h = air.herd @herd async tile (%x, %y) in (%hx=%c1_s, %hy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %tb, %b = air.execute -> (memref<64xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<64xbf16, 2 : i32>
            air.execute_terminator %m : memref<64xbf16, 2 : i32>
          }
          %p1 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%a = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%a] @w[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            %p = air.channel.put async [%g] @r[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            scf.yield %p : !air.async.token
          }
          %p2 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%a = %p1) -> (!air.async.token) {
            %g = air.channel.get async [%a] @w[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            %p = air.channel.put async [%g] @r[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            scf.yield %p : !air.async.token
          }
        }
      }
    }
    return
  }

  func.func @unrolled_core_loop(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f1 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @w[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z1 = air.wait_all async
      %d1 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @r[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %s = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %h = air.herd @herd async tile (%x, %y) in (%hx=%c1_s, %hy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 2 : index
          %tb, %b = air.execute -> (memref<64xbf16, 2 : i32>) {
            %m = memref.alloc() : memref<64xbf16, 2 : i32>
            air.execute_terminator %m : memref<64xbf16, 2 : i32>
          }
          %p1 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%a = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%a] @w[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            %p = air.channel.put async [%g] @r[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            %g2 = air.channel.get async [%p] @w[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            %p2 = air.channel.put async [%g2] @r[%x, %y] (%b[] [] []) : (memref<64xbf16, 2 : i32>)
            scf.yield %p2 : !air.async.token
          }
        }
      }
    }
    return
  }

  func.func @blocking_wait_between(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @in[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      air.wait_all [%f]
      %z1 = air.wait_all async
      %d = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @out[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
    }
    return
  }

  func.func @unsigned_trips(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f = scf.for unsigned %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @in[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z1 = air.wait_all async
      %d = scf.for unsigned %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a] @out[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
    }
    return
  }

  func.func @start_used_in_body(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>) {
    %one = arith.constant 1 : index
    %l = air.launch async (%lx, %ly) in (%sx=%one, %sy=%one) args(%A=%arg0, %C=%arg1) : memref<*xbf16>, memref<*xbf16> attributes {air.preserve_shim_dma_order} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %z0 = air.wait_all async
      %f = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z0) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.put async [%a] @in[%c0, %c0] (%A[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
      %z1 = air.wait_all async
      %d = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a = %z1) -> (!air.async.token) : i32 {
        %o = arith.index_cast %i : i32 to index
        %t = air.channel.get async [%a, %z1] @out[%c0, %c0] (%C[%o] [%c64] [%c1]) : (memref<*xbf16>)
        scf.yield %t : !air.async.token
      }
    }
    return
  }
}
