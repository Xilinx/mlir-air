//===- opt_shim_dma_bds_split_chains.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-shim-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A host nest that takes one transfer of each of several channels per trip
// (one tile of a GEMM's C from each channel, say) cannot be one shim BD per
// channel. When the transfers are on distinct channels and touch disjoint
// elements, the nest becomes one nest per transfer, each folded into BDs and
// all started from the nest's start token.

// Rows 64 i and 64 i + 32, 32 rows each: one get per channel, both after %0.
// CHECK-LABEL: func.func @disjoint
// CHECK: %[[START:.*]] = air.wait_all async
// CHECK: %[[A:.*]] = air.channel.get async [%[[START]]] @c[%c0, %c0] (%arg0[%c0, %c0, %c0, %c0] [%c2, %c4, %c32, %c64] [%c16384, %c64, %c256, %c1])
// CHECK: %[[B:.*]] = air.channel.get async [%[[START]]] @c[%c1, %c0] (%arg0[%c0, %c0, %c32, %c0] [%c2, %c4, %c32, %c64] [%c16384, %c64, %c256, %c1])
// CHECK: air.wait_all [%[[A]], %[[B]]]
// CHECK-NOT: air.channel.get

module {
  air.channel @c [2, 1]
  func.func @disjoint(%buf: memref<128x256xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %0 = air.wait_all async
    %1 = scf.for %i = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
      %2 = scf.for %j = %c0 to %c4 step %c1 iter_args(%t1 = %t0) -> (!air.async.token) {
        %r0 = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%i]
        %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%j]
        %a = air.channel.get async [%t1] @c[%c0, %c0] (%buf[%r0, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId1} : (memref<128x256xbf16>)
        %r1 = affine.apply affine_map<()[s0] -> (s0 * 64 + 32)>()[%i]
        %b = air.channel.get async [%a] @c[%c1, %c0] (%buf[%r1, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId2} : (memref<128x256xbf16>)
        scf.yield %b : !air.async.token
      }
      scf.yield %2 : !air.async.token
    }
    air.wait_all [%1]
    return
  }
}

// -----

// Rows 64 i and 64 i + 16, 32 rows each, overlap: the transfers stay chained,
// a get per trip and channel.
// CHECK-LABEL: func.func @overlapping
// CHECK-COUNT-16: air.channel.get async
// CHECK-NOT: air.channel.get

module {
  air.channel @c [2, 1]
  func.func @overlapping(%buf: memref<128x256xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %0 = air.wait_all async
    %1 = scf.for %i = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
      %2 = scf.for %j = %c0 to %c4 step %c1 iter_args(%t1 = %t0) -> (!air.async.token) {
        %r0 = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%i]
        %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%j]
        %a = air.channel.get async [%t1] @c[%c0, %c0] (%buf[%r0, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId1} : (memref<128x256xbf16>)
        %r1 = affine.apply affine_map<()[s0] -> (s0 * 64 + 16)>()[%i]
        %b = air.channel.get async [%a] @c[%c1, %c0] (%buf[%r1, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId2} : (memref<128x256xbf16>)
        scf.yield %b : !air.async.token
      }
      scf.yield %2 : !air.async.token
    }
    air.wait_all [%1]
    return
  }
}

// -----

// A read and its write-back of one tile: they stay chained, trip by trip.
// CHECK-LABEL: func.func @read_write_back
// CHECK: %[[G:.*]] = air.channel.get async [%{{.*}}] @c[%c0, %c0]
// CHECK: air.channel.put async [%[[G]]] @c[%c1, %c0]

module {
  air.channel @c [2, 1]
  func.func @read_write_back(%buf: memref<128x256xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %0 = air.wait_all async
    %1 = scf.for %i = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
      %2 = scf.for %j = %c0 to %c4 step %c1 iter_args(%t1 = %t0) -> (!air.async.token) {
        %r0 = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%i]
        %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%j]
        %a = air.channel.get async [%t1] @c[%c0, %c0] (%buf[%r0, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId1} : (memref<128x256xbf16>)
        %r1 = affine.apply affine_map<()[s0] -> (s0 * 64 + 0)>()[%i]
        %b = air.channel.put async [%a] @c[%c1, %c0] (%buf[%r1, %col] [%c32, %c64] [%c256, %c1]) {metadata = @airMemcpyId2} : (memref<128x256xbf16>)
        scf.yield %b : !air.async.token
      }
      scf.yield %2 : !air.async.token
    }
    air.wait_all [%1]
    return
  }
}
