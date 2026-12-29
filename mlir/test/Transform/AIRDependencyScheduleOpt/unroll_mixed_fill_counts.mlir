//===- unroll_mixed_fill_counts.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A buffer filled once and sent twice, then filled and sent once per trip of a
// 16-trip loop: its fills are sent different numbers of times, which air-to-aie
// counts per fill only if each fill is a transfer of its own. The loop unrolls,
// though no IV reaches an offset and its trips reach the redundant-repeat limit.

// CHECK-LABEL: @unroll_mixed_fill_counts
// CHECK-NOT:   scf.for
// CHECK-COUNT-17: air.channel.get async {{.*}} @mix_in
// CHECK-NOT:   scf.for

module {
  air.channel @mix_in [1]
  air.channel @mix_out [1]
  func.func @unroll_mixed_fill_counts(%arg0: memref<69632xi8>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<69632xi8> {
      %p = air.channel.put async @mix_in[] (%a[] [] []) {id = 1 : i32} : (memref<69632xi8>)
      %1 = air.segment @seg_mix async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %t0, %buf = air.execute -> (memref<4096xi8, 1 : i32>) {
          %alloc = memref.alloc() : memref<4096xi8, 1 : i32>
          air.execute_terminator %alloc : memref<4096xi8, 1 : i32>
        }
        %g = air.channel.get async [%t0] @mix_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4096xi8, 1 : i32>)
        %s0 = air.channel.put async [%g] @mix_out[] (%buf[] [] []) {id = 3 : i32} : (memref<4096xi8, 1 : i32>)
        %s1 = air.channel.put async [%s0] @mix_out[] (%buf[] [] []) {id = 4 : i32} : (memref<4096xi8, 1 : i32>)
        %t = scf.for %iv = %c0 to %c16 step %c1 iter_args(%arg = %s1) -> (!air.async.token) {
          %f = air.channel.get async [%arg] @mix_in[] (%buf[] [] []) {id = 5 : i32} : (memref<4096xi8, 1 : i32>)
          %q = air.channel.put async [%f] @mix_out[] (%buf[] [] []) {id = 6 : i32} : (memref<4096xi8, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<4096xi8, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// The same loop with no transfer of the buffer outside it: every fill is sent
// once, so the loop stays rolled.

// CHECK-LABEL: @rolled_uniform_fill_counts
// CHECK:       scf.for
// CHECK:         air.channel.get async {{.*}} @uni_in
// CHECK:         air.channel.put async {{.*}} @uni_out
// CHECK:         scf.yield

module {
  air.channel @uni_in [1]
  air.channel @uni_out [1]
  func.func @rolled_uniform_fill_counts(%arg0: memref<65536xi8>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<65536xi8> {
      %p = air.channel.put async @uni_in[] (%a[] [] []) {id = 1 : i32} : (memref<65536xi8>)
      %1 = air.segment @seg_uni async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %t0, %buf = air.execute -> (memref<4096xi8, 1 : i32>) {
          %alloc = memref.alloc() : memref<4096xi8, 1 : i32>
          air.execute_terminator %alloc : memref<4096xi8, 1 : i32>
        }
        %t = scf.for %iv = %c0 to %c16 step %c1 iter_args(%arg = %t0) -> (!air.async.token) {
          %f = air.channel.get async [%arg] @uni_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4096xi8, 1 : i32>)
          %q = air.channel.put async [%f] @uni_out[] (%buf[] [] []) {id = 3 : i32} : (memref<4096xi8, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<4096xi8, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// A fill and a send outside the loop, and the same pair in it: every fill is
// still sent once, so the loop stays rolled.

// CHECK-LABEL: @rolled_outside_pair_same_count
// CHECK:       air.channel.get async {{.*}} @pair_in
// CHECK:       air.channel.put async {{.*}} @pair_out
// CHECK:       scf.for
// CHECK:         air.channel.get async {{.*}} @pair_in
// CHECK:         air.channel.put async {{.*}} @pair_out
// CHECK:         scf.yield

module {
  air.channel @pair_in [1]
  air.channel @pair_out [1]
  func.func @rolled_outside_pair_same_count(%arg0: memref<69632xi8>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<69632xi8> {
      %p = air.channel.put async @pair_in[] (%a[] [] []) {id = 1 : i32} : (memref<69632xi8>)
      %1 = air.segment @seg_pair async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        %t0, %buf = air.execute -> (memref<4096xi8, 1 : i32>) {
          %alloc = memref.alloc() : memref<4096xi8, 1 : i32>
          air.execute_terminator %alloc : memref<4096xi8, 1 : i32>
        }
        %g = air.channel.get async [%t0] @pair_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4096xi8, 1 : i32>)
        %s0 = air.channel.put async [%g] @pair_out[] (%buf[] [] []) {id = 3 : i32} : (memref<4096xi8, 1 : i32>)
        %t = scf.for %iv = %c0 to %c16 step %c1 iter_args(%arg = %s0) -> (!air.async.token) {
          %f = air.channel.get async [%arg] @pair_in[] (%buf[] [] []) {id = 4 : i32} : (memref<4096xi8, 1 : i32>)
          %q = air.channel.put async [%f] @pair_out[] (%buf[] [] []) {id = 5 : i32} : (memref<4096xi8, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<4096xi8, 1 : i32>
        }
      }
    }
    return
  }
}
