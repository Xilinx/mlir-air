//===- branch_loop_guarantee.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency-canonicalize | FileCheck %s

// A dependency is dropped only when another dependency of the op waits for it
// in every execution. A branch op's token waits only for what every region's
// yield waits for; an scf.for's iteration argument keeps its initial token's
// order only when the yield waits for the iteration argument.

// Only the then region waits for %1: when the else region runs, %3 must still
// wait for %1 itself.
// CHECK-LABEL: func.func @branch_one_region
// CHECK: %[[T1:.*]] = air.wait_all async [%{{.*}}]
// CHECK: %[[IF:.*]] = scf.if
// CHECK: air.wait_all async [%[[T1]], %[[IF]]]
func.func @branch_one_region(%c: i1) {
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %r = scf.if %c -> (!air.async.token) {
    %x = air.wait_all async [%t1]
    scf.yield %x : !air.async.token
  } else {
    %y = air.wait_all async
    scf.yield %y : !air.async.token
  }
  %z = air.wait_all async [%t1, %r]
  return
}

// Both regions wait for %1: %3 needs only the branch's token.
// CHECK-LABEL: func.func @branch_every_region
// CHECK: %[[IF:.*]] = scf.if
// CHECK: air.wait_all async [%[[IF]]]
func.func @branch_every_region(%c: i1) {
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %r = scf.if %c -> (!air.async.token) {
    %x = air.wait_all async [%t1]
    scf.yield %x : !air.async.token
  } else {
    %y = air.wait_all async [%t1]
    scf.yield %y : !air.async.token
  }
  %z = air.wait_all async [%t1, %r]
  return
}

// The yield does not wait for the iteration argument: from the second
// iteration on, %arg1 need not wait for %1, so %3 keeps it.
// CHECK-LABEL: func.func @loop_yield_not_carried
// CHECK: %[[T1:.*]] = air.wait_all async [%{{.*}}]
// CHECK: scf.for {{.*}} iter_args(%[[ARG:.*]] = %[[T1]])
// CHECK: air.wait_all async [%[[ARG]], %[[T1]]]
func.func @loop_yield_not_carried() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %t1) -> (!air.async.token) {
    %x = air.wait_all async [%a, %t1]
    %y = air.wait_all async
    scf.yield %y : !air.async.token
  }
  return
}

// The yield waits for the iteration argument: every iteration's argument waits
// for %1, so %3 drops it, and so does the op after the loop.
// CHECK-LABEL: func.func @loop_yield_carried
// CHECK: %[[FOR:.*]] = scf.for {{.*}} iter_args(%[[ARG:.*]] = %{{.*}})
// CHECK: air.wait_all async [%[[ARG]]]
// CHECK: air.wait_all async [%[[FOR]]]
func.func @loop_yield_carried() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %t1) -> (!air.async.token) {
    %x = air.wait_all async [%a, %t1]
    scf.yield %x : !air.async.token
  }
  %z = air.wait_all async [%t1, %r]
  return
}

// An scf.parallel's token waits for its initial token; a repeated dependency
// is dropped.
// CHECK-LABEL: func.func @parallel_and_repeat
// CHECK: %[[PAR:.*]] = scf.parallel
// CHECK: air.wait_all async [%[[PAR]]]
func.func @parallel_and_repeat() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %p = scf.parallel (%i) = (%c0) to (%c4) step (%c1) init (%t1) -> !air.async.token {
    %x = air.wait_all async
    scf.reduce(%x : !air.async.token) {
    ^bb0(%l: !air.async.token, %r: !air.async.token):
      %j = air.wait_all async [%l, %r]
      scf.reduce.return %j : !air.async.token
    }
  }
  %z = air.wait_all async [%t1, %p, %p]
  return
}

// A reduction that does not wait for its arguments: the loop's token need not
// wait for its initial token, so %3 keeps %1.
// CHECK-LABEL: func.func @parallel_reduce_not_joining
// CHECK: %[[T1:.*]] = air.wait_all async [%{{.*}}]
// CHECK: %[[PAR:.*]] = scf.parallel
// CHECK: air.wait_all async [%[[T1]], %[[PAR]]]
func.func @parallel_reduce_not_joining() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %p = scf.parallel (%i) = (%c0) to (%c4) step (%c1) init (%t1) -> !air.async.token {
    %x = air.wait_all async
    scf.reduce(%x : !air.async.token) {
    ^bb0(%l: !air.async.token, %r: !air.async.token):
      %j = air.wait_all async
      scf.reduce.return %j : !air.async.token
    }
  }
  %z = air.wait_all async [%t1, %p]
  return
}

// In a loop analysed twice (its yield does not wait for the iteration
// argument), %v is computed from %w, defined in a later block. %w's claim from
// the first analysis (through %arg1, %1) must not reach %z: %z keeps %1.
// CHECK-LABEL: func.func @blocks_out_of_order
// CHECK: %[[T1:.*]] = air.wait_all async [%{{.*}}]
// CHECK: scf.execute_region
// CHECK: %[[V:.*]] = air.wait_all async [%{{.*}}]
// CHECK-NEXT: air.wait_all async [%[[V]], %[[T1]]]
func.func @blocks_out_of_order() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t0 = air.wait_all async
  %t1 = air.wait_all async [%t0]
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %t1) -> (!air.async.token) {
    %e = scf.execute_region -> !air.async.token {
      cf.br ^bb2
    ^bb1:
      %v = air.wait_all async [%w]
      %z = air.wait_all async [%v, %t1]
      scf.yield %z : !air.async.token
    ^bb2:
      %w = air.wait_all async [%a]
      cf.br ^bb1
    }
    %y = air.wait_all async
    scf.yield %y : !air.async.token
  }
  return
}
