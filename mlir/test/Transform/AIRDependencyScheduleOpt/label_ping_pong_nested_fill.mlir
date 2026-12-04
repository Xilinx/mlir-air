//===- label_ping_pong_nested_fill.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-label-scf-for-to-ping-pong --split-input-file | FileCheck %s

// The outer loop's buffer takes one get a trip, but a nested loop's buffer
// takes one on each of the nested loop's three trips. Unrolled, the outer
// loop would duplicate that buffer too, and one copy would take several fills
// in a row: no loop is labeled (the nested one has an odd trip count).

// CHECK-LABEL: @nested_loop_fills
// CHECK-NOT: unroll

air.channel @c0 [1, 1]
air.channel @c1 [1, 1]
func.func private @use(memref<64xbf16, 2>, memref<32xbf16, 2>)
func.func @nested_loop_fills() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c8 = arith.constant 8 : index
  %t = air.wait_all async
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%tok = %t) -> (!air.async.token) {
    %tq, %q = air.execute [%tok] -> (memref<64xbf16, 2>) {
      %alloc = memref.alloc() : memref<64xbf16, 2>
      air.execute_terminator %alloc : memref<64xbf16, 2>
    }
    %gq = air.channel.get async [%tq] @c0[] (%q[] [] []) : (memref<64xbf16, 2>)
    %f = scf.for %j = %c0 to %c3 step %c1 iter_args(%tj = %gq) -> (!air.async.token) {
      %tk, %k = air.execute [%tj] -> (memref<32xbf16, 2>) {
        %alloc = memref.alloc() : memref<32xbf16, 2>
        air.execute_terminator %alloc : memref<32xbf16, 2>
      }
      %gk = air.channel.get async [%tk] @c1[] (%k[] [] []) : (memref<32xbf16, 2>)
      %tu = air.execute [%gk] {
        func.call @use(%q, %k) : (memref<64xbf16, 2>, memref<32xbf16, 2>) -> ()
      }
      %td = air.execute [%tu] {
        memref.dealloc %k : memref<32xbf16, 2>
      }
      scf.yield %td : !air.async.token
    }
    %tdq = air.execute [%f] {
      memref.dealloc %q : memref<64xbf16, 2>
    }
    scf.yield %tdq : !air.async.token
  }
  return
}

// -----

// The same with a nested loop of unknown trip count.

// CHECK-LABEL: @nested_loop_fills_dynamic
// CHECK-NOT: unroll
air.channel @c0 [1, 1]
air.channel @c1 [1, 1]
func.func private @use(memref<64xbf16, 2>, memref<32xbf16, 2>)
func.func @nested_loop_fills_dynamic(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %t = air.wait_all async
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%tok = %t) -> (!air.async.token) {
    %tq, %q = air.execute [%tok] -> (memref<64xbf16, 2>) {
      %alloc = memref.alloc() : memref<64xbf16, 2>
      air.execute_terminator %alloc : memref<64xbf16, 2>
    }
    %gq = air.channel.get async [%tq] @c0[] (%q[] [] []) : (memref<64xbf16, 2>)
    %f = scf.for %j = %c0 to %n step %c1 iter_args(%tj = %gq) -> (!air.async.token) {
      %tk, %k = air.execute [%tj] -> (memref<32xbf16, 2>) {
        %alloc = memref.alloc() : memref<32xbf16, 2>
        air.execute_terminator %alloc : memref<32xbf16, 2>
      }
      %gk = air.channel.get async [%tk] @c1[] (%k[] [] []) : (memref<32xbf16, 2>)
      %tu = air.execute [%gk] {
        func.call @use(%q, %k) : (memref<64xbf16, 2>, memref<32xbf16, 2>) -> ()
      }
      %td = air.execute [%tu] {
        memref.dealloc %k : memref<32xbf16, 2>
      }
      scf.yield %td : !air.async.token
    }
    %tdq = air.execute [%f] {
      memref.dealloc %q : memref<64xbf16, 2>
    }
    scf.yield %tdq : !air.async.token
  }
  return
}

// -----

// A nested loop of one trip that fills its buffer twice: one copy would take
// both fills. No loop is labeled.

// CHECK-LABEL: @nested_buffer_filled_twice
// CHECK-NOT: unroll
air.channel @c0 [1, 1]
air.channel @c1 [1, 1]
func.func private @use(memref<64xbf16, 2>, memref<32xbf16, 2>)
func.func @nested_buffer_filled_twice() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = air.wait_all async
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%tok = %t) -> (!air.async.token) {
    %tq, %q = air.execute [%tok] -> (memref<64xbf16, 2>) {
      %alloc = memref.alloc() : memref<64xbf16, 2>
      air.execute_terminator %alloc : memref<64xbf16, 2>
    }
    %gq = air.channel.get async [%tq] @c0[] (%q[] [] []) : (memref<64xbf16, 2>)
    %f = scf.for %j = %c0 to %c1 step %c1 iter_args(%tj = %gq) -> (!air.async.token) {
      %tk, %k = air.execute [%tj] -> (memref<32xbf16, 2>) {
        %alloc = memref.alloc() : memref<32xbf16, 2>
        air.execute_terminator %alloc : memref<32xbf16, 2>
      }
      %g0 = air.channel.get async [%tk] @c1[] (%k[] [] []) : (memref<32xbf16, 2>)
      %g1 = air.channel.get async [%g0] @c1[] (%k[] [] []) : (memref<32xbf16, 2>)
      %tu = air.execute [%g1] {
        func.call @use(%q, %k) : (memref<64xbf16, 2>, memref<32xbf16, 2>) -> ()
      }
      %td = air.execute [%tu] {
        memref.dealloc %k : memref<32xbf16, 2>
      }
      scf.yield %td : !air.async.token
    }
    %tdq = air.execute [%f] {
      memref.dealloc %q : memref<64xbf16, 2>
    }
    scf.yield %tdq : !air.async.token
  }
  return
}
