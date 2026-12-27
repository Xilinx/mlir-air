//===- nested_parallel_in_herd_async.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel -split-input-file -verify-diagnostics | FileCheck %s

// An async parallel loop with no result around a DMA whose token nothing
// waits for: its iterations still run in order, the token carried through the
// fors.

// CHECK-LABEL: func.func @no_result
// CHECK: air.herd
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[C:.*]] = air.wait_all async [%[[T]]]
// CHECK: air.channel.get async [{{.*}}%[[C]]{{.*}}]

module {
  func.func @no_result(%a: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %h = air.herd async tile (%tx, %ty) in (%nx = %c2, %ny = %c1) args(%m = %a) : memref<256xi32> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c16 = arith.constant 16 : index
      %t0, %buf = air.execute -> (memref<16xi32, 2>) {
        %al = memref.alloc() : memref<16xi32, 2>
        air.execute_terminator %al : memref<16xi32, 2>
      }
      scf.parallel (%i) = (%c0) to (%c2_0) step (%c1_0) {
        %off = arith.muli %i, %c16 : index
        %d = air.dma_memcpy_nd async [%t0] (%buf[] [] [], %m[%off] [%c16] [%c1_0]) : (memref<16xi32, 2>, memref<256xi32>)
        scf.reduce
      }
    }
    return
  }
}

// -----

// A DMA under an scf.if in the parallel loop's body waits for the iteration
// before, as one at the top of the body does.

// CHECK-LABEL: func.func @dma_in_if
// CHECK: air.herd
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[C:.*]] = air.wait_all async [%[[T]]]
// CHECK: scf.if
// CHECK: air.channel.get async [{{.*}}%[[C]]{{.*}}]

module {
  func.func @dma_in_if(%a: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %h = air.herd async tile (%tx, %ty) in (%nx = %c2, %ny = %c1) args(%m = %a) : memref<256xi32> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c16 = arith.constant 16 : index
      %t0, %buf = air.execute -> (memref<16xi32, 2>) {
        %al = memref.alloc() : memref<16xi32, 2>
        air.execute_terminator %al : memref<16xi32, 2>
      }
      %init = air.wait_all async [%t0]
      %p = scf.parallel (%i) = (%c0) to (%c2_0) step (%c1_0) init (%init) -> !air.async.token {
        %off = arith.muli %i, %c16 : index
        %cond = arith.cmpi eq, %tx, %c0 : index
        %r = scf.if %cond -> (!air.async.token) {
          %d = air.dma_memcpy_nd async [%t0] (%buf[] [] [], %m[%off] [%c16] [%c1_0]) : (memref<16xi32, 2>, memref<256xi32>)
          scf.yield %d : !air.async.token
        } else {
          %w = air.wait_all async [%t0]
          scf.yield %w : !air.async.token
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
}

// -----

// The reducer waits for a token besides the two it joins: run in order, the
// loop would no longer wait for it, so the pass stops.

module {
  func.func @extra_in_reducer(%a: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %h = air.herd async tile (%tx, %ty) in (%nx = %c2, %ny = %c1) args(%m = %a) : memref<256xi32> {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c16 = arith.constant 16 : index
      %t0, %buf = air.execute -> (memref<16xi32, 2>) {
        %al = memref.alloc() : memref<16xi32, 2>
        air.execute_terminator %al : memref<16xi32, 2>
      }
      %extra = air.wait_all async
      %init = air.wait_all async [%t0]
      // expected-error @+1 {{cannot run this parallel loop around DMAs in order}}
      %p = scf.parallel (%i) = (%c0) to (%c2_0) step (%c1_0) init (%init) -> !air.async.token {
        %off = arith.muli %i, %c16 : index
        %d = air.dma_memcpy_nd async [%t0] (%buf[] [] [], %m[%off] [%c16] [%c1_0]) : (memref<16xi32, 2>, memref<256xi32>)
        scf.reduce(%d : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %j = air.wait_all async [%x, %y, %extra]
          scf.reduce.return %j : !air.async.token
        }
      }
    }
    return
  }
}
