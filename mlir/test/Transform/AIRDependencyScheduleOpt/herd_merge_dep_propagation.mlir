//===- herd_merge_dep_propagation.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-isolate-async-dma-loop-nests="scope=func" --split-input-file | FileCheck %s

// Verify that MergeAIRHerdsPattern correctly propagates inter-herd async
// dependencies as intra-herd ordering when collapsing same-named herds into
// a single herd body. Five scenarios:
//   1. Linear chain  — herd_0 → herd_0 → herd_0 (transitive ordering)
//   2. Negative      — same-named herds with NO inter-herd dep (no
//                      spurious barrier should be inserted)
//   3. Multi-predecessor — herd_0 depends on TWO independent predecessor
//                          herds (barrier must aggregate both tokens)
//   4. Fan-out join  — predecessor herd's body ends with TWO parallel
//                      async ops; the next herd's barrier must wait on
//                      BOTH branches, not just the lexically last one
//   5. Free-only container — predecessor herd ends with an scf.for whose
//                            body only deallocates; the next herd must
//                            wait on the real-work fill, NOT on the
//                            dealloc loop's "freed memory" token

//===----------------------------------------------------------------------===//
// Scenario 1: linear chain. Three @herd_0 instances, each depending on the
// previous. After merge, the body must preserve the ordering as intra-herd
// async deps. The single-source barrier wait_all is folded away by
// canonicalisation, leaving direct token edges between the cloned execute
// ops.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @chain
// Single merged herd (all three @herd_0 collapse into one):
// CHECK: air.herd @herd_0 async
// CHECK-NOT: air.herd @herd_0
// First fill (from producer herd):
// CHECK: %[[FILL0:.*]] = air.execute
// CHECK: linalg.fill ins(%c0_i16
// Second fill (from middle herd) must depend on the first:
// CHECK: %[[FILL1:.*]] = air.execute {{\[}}%[[FILL0]]{{\]}}
// CHECK: linalg.fill ins(%c1_i16
// channel.put (from output herd) must depend transitively on the second:
// CHECK: air.channel.put async {{\[}}%[[FILL1]]{{\]}}

module {
  air.channel @channel_out_a [1, 1]
  func.func @chain(%arg0: memref<32x32xi16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%arg5=%arg0) : memref<32x32xi16> attributes {id = 1 : i32} {
      %1 = air.segment @seg async attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %async_token_0, %alloc_L1 = air.execute -> (memref<1x1x4x8x4x8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<1x1x4x8x4x8xi16, 2 : i32>
          air.execute_terminator %a : memref<1x1x4x8x4x8xi16, 2 : i32>
        } {id = 1 : i32}
        // Herd 1: fill with 0
        %2 = air.herd @herd_0 async [%async_token_0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%buf=%alloc_L1) : memref<1x1x4x8x4x8xi16, 2 : i32> attributes {id = 3 : i32} {
          %cst = arith.constant 0 : i16
          %subview = memref.subview %buf[%tx, %ty, 0, 0, 0, 0] [1, 1, 4, 8, 4, 8] [1, 1, 1, 1, 1, 1] : memref<1x1x4x8x4x8xi16, 2 : i32> to memref<1x1x4x8x4x8xi16, strided<[1024, 1024, 256, 32, 8, 1], offset: ?>, 2 : i32>
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%subview : memref<1x1x4x8x4x8xi16, strided<[1024, 1024, 256, 32, 8, 1], offset: ?>, 2 : i32>)
          } {id = 4 : i32}
        }
        // Herd 2: fill with 1, depends on herd 1
        %3 = air.herd @herd_0 async [%2] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%buf=%alloc_L1) : memref<1x1x4x8x4x8xi16, 2 : i32> attributes {id = 5 : i32} {
          %cst = arith.constant 1 : i16
          %subview = memref.subview %buf[%tx, %ty, 0, 0, 0, 0] [1, 1, 4, 8, 4, 8] [1, 1, 1, 1, 1, 1] : memref<1x1x4x8x4x8xi16, 2 : i32> to memref<1x1x4x8x4x8xi16, strided<[1024, 1024, 256, 32, 8, 1], offset: ?>, 2 : i32>
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%subview : memref<1x1x4x8x4x8xi16, strided<[1024, 1024, 256, 32, 8, 1], offset: ?>, 2 : i32>)
          } {id = 6 : i32}
        }
        // Herd 3: channel.put, depends on herd 2
        %4 = air.herd @herd_0 async [%3] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%buf=%alloc_L1) : memref<1x1x4x8x4x8xi16, 2 : i32> attributes {id = 7 : i32} {
          %ci1 = arith.constant 1 : index
          %ci4 = arith.constant 4 : index
          %ci8 = arith.constant 8 : index
          %ci32 = arith.constant 32 : index
          %ci256 = arith.constant 256 : index
          %ci1024 = arith.constant 1024 : index
          %5 = air.channel.put async @channel_out_a[%tx, %ty] (%buf[%tx, %ty, %tx, %tx, %tx, %tx] [%ci1, %ci1, %ci8, %ci4, %ci4, %ci8] [%ci1024, %ci1024, %ci32, %ci8, %ci256, %ci1]) {id = 8 : i32} : (memref<1x1x4x8x4x8xi16, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 2: negative. Two same-named herds operating on DISJOINT buffers
// with NO inter-herd dependency. Merge must collapse them into a single
// herd body without inserting a spurious barrier or serialising the two
// independent fills.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @negative_no_dep
// Single merged herd:
// CHECK: air.herd @herd_n async
// CHECK-NOT: air.herd @herd_n
// First fill has no async deps (empty bracket list elided):
// CHECK: air.execute {
// CHECK: linalg.fill ins(%c7_i16
// No barrier wait_all between the two independent fills:
// CHECK-NOT: air.wait_all
// Second fill also has no async deps — it must NOT have been pessimised
// to depend on the first:
// CHECK: air.execute {
// CHECK: linalg.fill ins(%c9_i16

module {
  func.func @negative_no_dep() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) attributes {id = 1 : i32} {
      %1 = air.segment @seg async attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %async_token_a, %allocA = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        } {id = 1 : i32}
        %async_token_b, %allocB = air.execute -> (memref<8xi16, 2 : i32>) {
          %b = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %b : memref<8xi16, 2 : i32>
        } {id = 2 : i32}
        // Two independent same-named herds; no inter-herd token dep.
        %2 = air.herd @herd_n async [%async_token_a] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufA=%allocA) : memref<8xi16, 2 : i32> attributes {id = 3 : i32} {
          %cst = arith.constant 7 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufA : memref<8xi16, 2 : i32>)
          } {id = 4 : i32}
        }
        %3 = air.herd @herd_n async [%async_token_b] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufB=%allocB) : memref<8xi16, 2 : i32> attributes {id = 5 : i32} {
          %cst = arith.constant 9 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufB : memref<8xi16, 2 : i32>)
          } {id = 6 : i32}
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 3: multi-predecessor. Herd 3 depends on BOTH herd 1 AND herd 2
// (independent predecessors). Merge must aggregate both predecessors'
// tokens into the dependent group's barrier — exercising the
// `barrierDeps` SmallVector code path with size > 1.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @multi_predecessor
// CHECK: air.herd @herd_m async
// CHECK-NOT: air.herd @herd_m
// Two independent producer fills (different buffers):
// CHECK: %[[FILL_A:.*]] = air.execute
// CHECK: linalg.fill ins(%c1_i16
// CHECK: %[[FILL_B:.*]] = air.execute
// CHECK: linalg.fill ins(%c2_i16
// Consumer fill must depend on BOTH predecessors. The dep list is order-
// dependent on canonicalisation; the current pipeline emits B then A.
// CHECK: air.execute {{\[}}%[[FILL_B]], %[[FILL_A]]{{\]}}
// CHECK: linalg.fill ins(%c3_i16

module {
  func.func @multi_predecessor() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) attributes {id = 1 : i32} {
      %1 = air.segment @seg async attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %async_token_a, %allocA = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        } {id = 1 : i32}
        %async_token_b, %allocB = air.execute -> (memref<8xi16, 2 : i32>) {
          %b = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %b : memref<8xi16, 2 : i32>
        } {id = 2 : i32}
        %async_token_c, %allocC = air.execute -> (memref<8xi16, 2 : i32>) {
          %c = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %c : memref<8xi16, 2 : i32>
        } {id = 3 : i32}
        // Two independent producer herds (different buffers, no shared deps).
        %2 = air.herd @herd_m async [%async_token_a] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufA=%allocA) : memref<8xi16, 2 : i32> attributes {id = 4 : i32} {
          %cst = arith.constant 1 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufA : memref<8xi16, 2 : i32>)
          } {id = 5 : i32}
        }
        %3 = air.herd @herd_m async [%async_token_b] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufB=%allocB) : memref<8xi16, 2 : i32> attributes {id = 6 : i32} {
          %cst = arith.constant 2 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufB : memref<8xi16, 2 : i32>)
          } {id = 7 : i32}
        }
        // Consumer herd depends on BOTH predecessor herds.
        %4 = air.herd @herd_m async [%2, %3, %async_token_c] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufC=%allocC) : memref<8xi16, 2 : i32> attributes {id = 8 : i32} {
          %cst = arith.constant 3 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufC : memref<8xi16, 2 : i32>)
          } {id = 9 : i32}
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 4: parallel fan-out at body end. The producer herd's body ends
// with TWO independent async ops (parallel branches that write to disjoint
// buffers). The consumer herd's first op must wait on BOTH branches.
//
// This is a true regression test: with the original single-overwrite
// `lastToken` (only the lexically last op recorded as the predecessor's
// completion token), the consumer would only depend on ONE branch and the
// other would race. Data-flow canonicalisation does NOT restore the lost
// edge here because the lost producer writes to a buffer the consumer
// never reads.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @fanout_join
// CHECK: air.herd @herd_f async
// CHECK-NOT: air.herd @herd_f
// Two parallel producer fills (no inter-dep, disjoint buffers):
// CHECK: %[[FILL_P1:.*]] = air.execute
// CHECK: linalg.fill ins(%c1_i16
// CHECK: %[[FILL_P2:.*]] = air.execute
// CHECK: linalg.fill ins(%c2_i16
// Consumer fill must depend on BOTH parallel producer tokens. The
// pipeline emits the second producer's token first in the dep list.
// CHECK: air.execute {{\[}}%[[FILL_P2]], %[[FILL_P1]]{{\]}}
// CHECK: linalg.fill ins(%c9_i16

module {
  func.func @fanout_join() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) attributes {id = 1 : i32} {
      %1 = air.segment @seg async attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %async_token_a, %allocA = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        } {id = 1 : i32}
        %async_token_b, %allocB = air.execute -> (memref<8xi16, 2 : i32>) {
          %b = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %b : memref<8xi16, 2 : i32>
        } {id = 2 : i32}
        %async_token_c, %allocC = air.execute -> (memref<8xi16, 2 : i32>) {
          %c = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %c : memref<8xi16, 2 : i32>
        } {id = 3 : i32}
        // Producer herd body ends with TWO parallel fills on disjoint buffers.
        %2 = air.herd @herd_f async [%async_token_a, %async_token_b] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufA=%allocA, %bufB=%allocB) : memref<8xi16, 2 : i32>, memref<8xi16, 2 : i32> attributes {id = 4 : i32} {
          %cst1 = arith.constant 1 : i16
          %cst2 = arith.constant 2 : i16
          %t1 = air.execute {
            linalg.fill ins(%cst1 : i16) outs(%bufA : memref<8xi16, 2 : i32>)
          } {id = 5 : i32}
          %t2 = air.execute {
            linalg.fill ins(%cst2 : i16) outs(%bufB : memref<8xi16, 2 : i32>)
          } {id = 6 : i32}
        }
        // Consumer herd writes to a buffer NEITHER producer fill touched —
        // so memref-flow canonicalisation cannot re-derive the deps. The
        // explicit token chain is the only ordering signal.
        %3 = air.herd @herd_f async [%2, %async_token_c] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufC=%allocC) : memref<8xi16, 2 : i32> attributes {id = 7 : i32} {
          %cst3 = arith.constant 9 : i16
          %t = air.execute {
            linalg.fill ins(%cst3 : i16) outs(%bufC : memref<8xi16, 2 : i32>)
          } {id = 8 : i32}
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 5: free-only container at end of producer body. The producer
// herd's body ends with an scf.for whose body only deallocates a buffer.
// The scf.for is async and has a token, but its only memory effect is
// `Free`. The consumer herd's first op must wait on the producer's REAL
// WORK (the fill), NOT on the dealloc-loop's "freed memory" token.
//
// True regression test for the generalised free-only filter: the original
// narrow check only inspected `air.execute` bodies for `memref.dealloc`,
// missing scf.for / affine.if / etc. wrapping a dealloc, and would pick
// the dealloc loop's token as the group's completion signal.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @free_only_container
// CHECK: air.herd @herd_d async
// CHECK-NOT: air.herd @herd_d
// Producer fill on its own buffer:
// CHECK: %[[FILL_TOK:.*]] = air.execute
// CHECK: linalg.fill ins(%c7_i16
// Producer's scf.for-of-deallocs (still emitted, just not chosen as the
// group's live-out):
// CHECK: scf.for
// CHECK: memref.dealloc
// Consumer fill must depend on the producer FILL token, NOT on the
// scf.for token.
// CHECK: air.execute {{\[}}%[[FILL_TOK]]{{\]}}
// CHECK: linalg.fill ins(%c9_i16

module {
  func.func @free_only_container() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) attributes {id = 1 : i32} {
      %1 = air.segment @seg async attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %async_token_a, %allocA = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        } {id = 1 : i32}
        %async_token_b, %allocB = air.execute -> (memref<8xi16, 2 : i32>) {
          %b = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %b : memref<8xi16, 2 : i32>
        } {id = 2 : i32}
        // Producer: fill, then async scf.for body of only dealloc.
        %2 = air.herd @herd_d async [%async_token_a] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufA=%allocA) : memref<8xi16, 2 : i32> attributes {id = 3 : i32} {
          %cstv = arith.constant 7 : i16
          %ci0 = arith.constant 0 : index
          %ci1 = arith.constant 1 : index
          %ci2 = arith.constant 2 : index
          %tfill = air.execute {
            linalg.fill ins(%cstv : i16) outs(%bufA : memref<8xi16, 2 : i32>)
          } {id = 4 : i32}
          %seed = air.wait_all async [%tfill]
          %loop = scf.for %iv = %ci0 to %ci2 step %ci1 iter_args(%tok = %seed) -> (!air.async.token) {
            %tdealloc = air.execute [%tok] {
              memref.dealloc %bufA : memref<8xi16, 2 : i32>
            } {id = 99 : i32}
            scf.yield %tdealloc : !air.async.token
          }
        }
        // Consumer.
        %3 = air.herd @herd_d async [%2, %async_token_b] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%bufB=%allocB) : memref<8xi16, 2 : i32> attributes {id = 5 : i32} {
          %cst = arith.constant 9 : i16
          %t = air.execute {
            linalg.fill ins(%cst : i16) outs(%bufB : memref<8xi16, 2 : i32>)
          } {id = 6 : i32}
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 6: ops between the herds. A wait_all and a dealloc outside the
// herds wait for one herd, and the next herd waits for them; each herd body
// has loops of its own. Each herd but the last becomes a wait_all on its own
// dependencies, which stay outside the merged herd.
//===----------------------------------------------------------------------===//

// The wait_alls have no users left and fold away. The module would not
// verify if a token of the merged body were used outside it. Each herd waited
// for the one before through a wait_all, so each body's loop starts after the
// loop before it.
// CHECK-LABEL: func.func @ops_between
// CHECK: %[[A:.*]], %{{.*}} = air.execute -> (memref<8xi16, 2 : i32>)
// CHECK: %[[H:.*]] = air.herd @herd_0 async [%[[A]]]
// CHECK: %[[L0:.*]] = scf.for
// CHECK: %[[L1:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %[[L0]])
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[L1]])
// CHECK-NOT: air.herd @herd_0
// CHECK: air.execute [%[[H]]]
// CHECK-NEXT: memref.dealloc

module {
  func.func @ops_between(%arg0: memref<8xi16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t0, %buf = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<8xi16, 2 : i32> {
          %c0 = arith.constant 0 : index
          %c2 = arith.constant 2 : index
          %c1_1 = arith.constant 1 : index
          %cst = arith.constant 0 : i16
          %w = air.wait_all async
          %l = scf.for %i = %c0 to %c2 step %c1_1 iter_args(%d = %w) -> (!air.async.token) {
            %e = air.execute [%d] {
              linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
            }
            scf.yield %e : !air.async.token
          }
        }
        %w0 = air.wait_all async [%h0]
        %h1 = air.herd @herd_0 async [%w0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<8xi16, 2 : i32> {
          %c0 = arith.constant 0 : index
          %c2 = arith.constant 2 : index
          %c1_1 = arith.constant 1 : index
          %cst = arith.constant 1 : i16
          %w = air.wait_all async
          %l = scf.for %i = %c0 to %c2 step %c1_1 iter_args(%d = %w) -> (!air.async.token) {
            %e = air.execute [%d] {
              linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
            }
            scf.yield %e : !air.async.token
          }
        }
        %w1 = air.wait_all async [%h1]
        %h2 = air.herd @herd_0 async [%w1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<8xi16, 2 : i32> {
          %c0 = arith.constant 0 : index
          %c2 = arith.constant 2 : index
          %c1_1 = arith.constant 1 : index
          %cst = arith.constant 2 : i16
          %w = air.wait_all async
          %l = scf.for %i = %c0 to %c2 step %c1_1 iter_args(%d = %w) -> (!air.async.token) {
            %e = air.execute [%d] {
              linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
            }
            scf.yield %e : !air.async.token
          }
        }
        %t3 = air.execute [%h2] {
          memref.dealloc %buf : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 7: an op between the herds waits for the first. Merging would move
// the first herd's body after it, so the herds are not merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @real_op_between
// CHECK: %[[H0:.*]] = air.herd @herd_0
// CHECK: %[[M:.*]] = air.execute [%[[H0]]]
// CHECK-NEXT: memref.load
// CHECK: air.herd @herd_0 async [%[[M]]]

module {
  func.func @real_op_between() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %buf = air.execute -> (memref<8xi16, 1 : i32>) {
          %a = memref.alloc() : memref<8xi16, 1 : i32>
          air.execute_terminator %a : memref<8xi16, 1 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<8xi16, 1 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 1 : i32>)
          }
        }
        %m = air.execute [%h0] {
          %v = memref.load %buf[%c0] : memref<8xi16, 1 : i32>
          memref.store %v, %buf[%c1_0] : memref<8xi16, 1 : i32>
        }
        %h1 = air.herd @herd_0 async [%m] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<8xi16, 1 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 1 : i32>)
          }
        }
        %t3 = air.execute [%h1] {
          memref.dealloc %buf : memref<8xi16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 8: an op after the herds waits for the first only, through a
// wait_all. The first herd's body is in the merged herd now, so the op waits
// for the merged herd.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @op_after_waits_for_first
// CHECK: %[[A:.*]], %[[BUF0:.*]] = air.execute -> (memref<8xi16, 2 : i32>)
// CHECK: %[[H:.*]] = air.herd @herd_0 async
// CHECK-NOT: air.herd @herd_0
// CHECK: air.execute [{{.*}}%[[H]]{{.*}}]
// CHECK-NEXT: memref.dealloc %[[BUF0]]

module {
  func.func @op_after_waits_for_first() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %buf1 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %w0 = air.wait_all async [%h0]
        %h1 = air.herd @herd_0 async [%t1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t2 = air.execute [%w0] {
          memref.dealloc %buf0 : memref<8xi16, 2 : i32>
        }
        %t3 = air.execute [%h1] {
          memref.dealloc %buf1 : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 9: an op between the herds waits for the first but uses none of
// its buffers or channels (an L2 transfer for the second herd). Moving the
// first herd's body after it changes nothing, so the herds are merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @unrelated_op_between
// CHECK: air.channel.put async{{.*}}@chan_b
// CHECK: air.herd @herd_0
// CHECK: air.channel.get async{{.*}}@chan_b
// CHECK-NOT: air.herd @herd_0

module {
  air.channel @chan_b [1, 1]
  func.func @unrelated_op_between() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %buf1 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t2, %l2 = air.execute -> (memref<8xi16, 1 : i32>) {
          %a = memref.alloc() : memref<8xi16, 1 : i32>
          air.execute_terminator %a : memref<8xi16, 1 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %p = air.channel.put async [%h0, %t2] @chan_b[] (%l2[] [] []) : (memref<8xi16, 1 : i32>)
        %h1 = air.herd @herd_0 async [%t1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %g = air.channel.get async @chan_b[%tx, %ty] (%b[] [] []) : (memref<8xi16, 2 : i32>)
        }
        %t3 = air.execute [%h0, %h1] {
          memref.dealloc %buf0 : memref<8xi16, 2 : i32>
        }
        %t4 = air.execute [%h1] {
          memref.dealloc %buf1 : memref<8xi16, 2 : i32>
        }
        %t5 = air.execute [%p] {
          memref.dealloc %l2 : memref<8xi16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 10: the second herd waits for an scf.if between the herds, which
// launches work waiting for the first herd. Whether the scf.if's token waits
// for the first herd is not known, so the herds are not merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @region_op_between
// CHECK: air.herd @herd_0
// CHECK: scf.if
// CHECK: air.herd @herd_0

module {
  func.func @region_op_between(%c: i1) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%cc=%c) : i1 {
      %1 = air.segment @seg async args(%cs=%cc) : i1 {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %buf1 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %i = scf.if %cs -> (!air.async.token) {
          %e = air.execute [%h0] {
            memref.dealloc %buf0 : memref<8xi16, 2 : i32>
          }
          %w = air.wait_all async
          scf.yield %w : !air.async.token
        } else {
          %w = air.wait_all async
          scf.yield %w : !air.async.token
        }
        %h1 = air.herd @herd_0 async [%t1, %i] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t4 = air.execute [%h1] {
          memref.dealloc %buf1 : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 11: a channel.put after the herds waits for the first herd and
// sends its buffer to the last herd. Making the put wait for the merged herd
// would deadlock, so the herds are not merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @put_after_feeds_last
// CHECK: air.herd @herd_0
// CHECK: air.herd @herd_0
// CHECK: air.channel.put

module {
  air.channel @chan_c [1, 1]
  func.func @put_after_feeds_last() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %t0, %src = air.execute -> (memref<8xi16, 1 : i32>) {
          %a = memref.alloc() : memref<8xi16, 1 : i32>
          air.execute_terminator %a : memref<8xi16, 1 : i32>
        }
        %t1, %dst = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%src) : memref<8xi16, 1 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 1 : i32>)
          }
        }
        %h1 = air.herd @herd_0 async [%t1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%dst) : memref<8xi16, 2 : i32> {
          %g = air.channel.get async @chan_c[%tx, %ty] (%b[] [] []) : (memref<8xi16, 2 : i32>)
        }
        %p = air.channel.put async [%h0] @chan_c[] (%src[] [] []) : (memref<8xi16, 1 : i32>)
        %t3 = air.execute [%p] {
          memref.dealloc %src : memref<8xi16, 1 : i32>
        }
        %t4 = air.execute [%h1] {
          memref.dealloc %dst : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 12: a dealloc after the herds waits for the first herd and frees a
// buffer selected at run time. Which buffer it is is not known, so it may be
// the first herd's: it waits for the merged herd.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @dealloc_of_selected_buffer
// CHECK: %{{.*}}, %[[SEL:.*]] = air.execute [{{.*}}] ->
// CHECK-NEXT: arith.select
// CHECK: %[[H:.*]] = air.herd @herd_0
// CHECK-NOT: air.herd @herd_0
// CHECK: air.execute [{{.*}}%[[H]]{{.*}}]
// CHECK-NEXT: memref.dealloc %[[SEL]]

module {
  func.func @dealloc_of_selected_buffer(%c: i1) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%cc=%c) : i1 {
      %1 = air.segment @seg async args(%cs=%cc) : i1 {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %buf1 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t2, %buf2 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %ts, %sel = air.execute [%t0, %t2] -> (memref<8xi16, 2 : i32>) {
          %s = arith.select %cs, %buf0, %buf2 : memref<8xi16, 2 : i32>
          air.execute_terminator %s : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %w0 = air.wait_all async [%h0, %ts]
        %h1 = air.herd @herd_0 async [%t1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t3 = air.execute [%w0] {
          memref.dealloc %sel : memref<8xi16, 2 : i32>
        }
        %t4 = air.execute [%h1] {
          memref.dealloc %buf1 : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 13: as in a tiled matmul, the last herd waits for the herd before
// it and for an L2 put loop that starts after the first herd (the L2 buffer
// is freed after the last herd, so the wait stays). Which token the loop's
// result waits for is not known, but the last herd is ordered after the
// first through the middle one anyway, so the herds are merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @loop_between_ordered_herds
// CHECK: air.herd @herd_0
// CHECK-NOT: air.herd @herd_0

module {
  air.channel @chan_d [1, 1]
  func.func @loop_between_ordered_herds(%out: memref<8xi16>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%o=%out) : memref<8xi16> {
      %1 = air.segment @seg async args(%o2=%o) : memref<8xi16> {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %t0, %acc = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %l2 = air.execute -> (memref<8xi16, 1 : i32>) {
          %a = memref.alloc() : memref<8xi16, 1 : i32>
          air.execute_terminator %a : memref<8xi16, 1 : i32>
        }
        %hP = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 0 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %w = air.wait_all async [%hP, %t1]
        %l = scf.for %i = %c0 to %c2 step %c1_0 iter_args(%d = %w) -> (!air.async.token) {
          %p = air.channel.put async [%d] @chan_d[] (%l2[] [] []) : (memref<8xi16, 1 : i32>)
          scf.yield %p : !air.async.token
        }
        %g = scf.for %i = %c0 to %c2 step %c1_0 iter_args(%d = %t1) -> (!air.async.token) {
          %q = air.channel.get async [%d] @chan_d[] (%o2[] [] []) : (memref<8xi16>)
          scf.yield %q : !air.async.token
        }
        %hA = air.herd @herd_0 async [%hP] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 1 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %hB = air.herd @herd_0 async [%l, %hA] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t3 = air.execute [%hB] {
          memref.dealloc %acc : memref<8xi16, 2 : i32>
        }
        %t5 = air.execute [%hB, %g] {
          memref.dealloc %l2 : memref<8xi16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 14: the last herd waits for the second and for an scf.if that
// waits for the first two herds and touches no buffer. Through the
// scf.if, the last herd may wait for the first, and nothing else orders it
// after the first, so the herds are not merged.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @region_op_unordered_herd
// CHECK: air.herd @herd_0
// CHECK: air.herd @herd_0
// CHECK: scf.if
// CHECK: air.herd @herd_0

module {
  func.func @region_op_unordered_herd(%c: i1) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%cc=%c) : i1 {
      %1 = air.segment @seg async args(%cs=%cc) : i1 {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %buf1 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %h1 = air.herd @herd_0 async [%t1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 5 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %i = scf.if %cs -> (!air.async.token) {
          %w = air.wait_all async [%h0, %h1]
          scf.yield %w : !air.async.token
        } else {
          %w = air.wait_all async [%h1]
          scf.yield %w : !air.async.token
        }
        %h2 = air.herd @herd_0 async [%i, %h1] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf1) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t3 = air.execute [%h0] {
          memref.dealloc %buf0 : memref<8xi16, 2 : i32>
        }
        %t4 = air.execute [%h2] {
          memref.dealloc %buf1 : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 15: the last herd waits for an L2 put loop that feeds the middle
// herd (the L2 buffer is freed after the last herd). The merged herd starts
// after every herd's dependencies; waiting for the loop there would make the
// middle herd's gets wait for the puts they receive. The last herd shares
// nothing with the loop, so the merged herd does not wait for it, and the
// dealloc that waited for the last herd waits for the loop instead.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @loop_feeding_middle_herd
// CHECK: %[[L:.*]] = scf.for
// CHECK: %[[H:.*]] = air.herd @herd_0 async [%{{[^]]*}}]
// CHECK-NOT: air.herd @herd_0
// CHECK: air.execute [{{.*}}%[[L]]{{.*}}]
// CHECK-NEXT: memref.dealloc

module {
  air.channel @chan_d [1, 1]
  func.func @loop_feeding_middle_herd() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %t0, %acc = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %t1, %l2 = air.execute -> (memref<8xi16, 1 : i32>) {
          %a = memref.alloc() : memref<8xi16, 1 : i32>
          air.execute_terminator %a : memref<8xi16, 1 : i32>
        }
        %hP = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 0 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %w = air.wait_all async [%hP, %t1]
        %l = scf.for %i = %c0 to %c2 step %c1_0 iter_args(%d = %w) -> (!air.async.token) {
          %p = air.channel.put async [%d] @chan_d[] (%l2[] [] []) : (memref<8xi16, 1 : i32>)
          scf.yield %p : !air.async.token
        }
        %hA = air.herd @herd_0 async [%hP] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %c0_1 = arith.constant 0 : index
          %c2_1 = arith.constant 2 : index
          %c1_1 = arith.constant 1 : index
          %w1 = air.wait_all async
          %r = scf.for %j = %c0_1 to %c2_1 step %c1_1 iter_args(%d = %w1) -> (!air.async.token) {
            %g = air.channel.get async [%d] @chan_d[%tx, %ty] (%b[] [] []) : (memref<8xi16, 2 : i32>)
            scf.yield %g : !air.async.token
          }
        }
        %hB = air.herd @herd_0 async [%l, %hA] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%acc) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %t3 = air.execute [%hB] {
          memref.dealloc %acc : memref<8xi16, 2 : i32>
        }
        %t5 = air.execute [%hB] {
          memref.dealloc %l2 : memref<8xi16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Scenario 16: the last herd takes an index an air.execute computes after the
// first herd. The execute touches no buffer, but the merged herd reads its
// result, so it still waits for it.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @herd_operand_from_execute
// CHECK: %[[E:.*]], %{{.*}} = air.execute [%{{.*}}] -> (index)
// CHECK: air.herd @herd_0 async [{{.*}}%[[E]]{{.*}}]
// CHECK-NOT: air.herd @herd_0

module {
  func.func @herd_operand_from_execute(%n: index) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%nn=%n) : index {
      %1 = air.segment @seg async args(%ns=%nn) : index {
        %c1_0 = arith.constant 1 : index
        %t0, %buf0 = air.execute -> (memref<8xi16, 2 : i32>) {
          %a = memref.alloc() : memref<8xi16, 2 : i32>
          air.execute_terminator %a : memref<8xi16, 2 : i32>
        }
        %h0 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0) : memref<8xi16, 2 : i32> {
          %cst = arith.constant 7 : i16
          %e = air.execute {
            linalg.fill ins(%cst : i16) outs(%b : memref<8xi16, 2 : i32>)
          }
        }
        %te, %idx = air.execute [%h0] -> (index) {
          %i = arith.addi %ns, %c1_0 : index
          air.execute_terminator %i : index
        }
        %h1 = air.herd @herd_0 async [%h0, %te] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf0, %i=%idx) : memref<8xi16, 2 : i32>, index {
          %cst = arith.constant 3 : i16
          %e = air.execute {
            memref.store %cst, %b[%i] : memref<8xi16, 2 : i32>
          }
        }
        %t3 = air.execute [%h1] {
          memref.dealloc %buf0 : memref<8xi16, 2 : i32>
        }
      }
    }
    return
  }
}
