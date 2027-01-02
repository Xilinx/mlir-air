//===- opt_shim_dma_bds_interleaved_room.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-shim-dma-bds="device=npu2" | FileCheck %s

air.channel @channel_0 [1, 1]
// Eight row blocks of one buffer a trip, too far apart for one BD, on a shim
// tile whose other two channels hold at most four tasks each: a chain of eight
// BDs fits the tile's sixteen, so the loop is kept.

// CHECK-LABEL: func.func @eight_pieces_room
// CHECK: scf.for
// CHECK-COUNT-8: air.channel.put {{.*}}@channel_0[] (%arg0
// CHECK: scf.yield
// CHECK-NOT: air.channel.put
// CHECK: return

// With a third other channel on the tile, there is room for four only: the
// loop is unrolled.

// CHECK-LABEL: func.func @eight_pieces_no_room
// CHECK-NOT: scf.for
// CHECK: return
aie.device(npu2) @gemm {
  %t0 = aie.tile(0, 0)
  %t1 = aie.tile(1, 0)
  aie.shim_dma_allocation @a0(%t0, MM2S, 1)
  aie.shim_dma_allocation @b0(%t0, MM2S, 0)
  aie.shim_dma_allocation @c0(%t0, S2MM, 0)
  aie.shim_dma_allocation @a1(%t1, MM2S, 1)
  aie.shim_dma_allocation @b1(%t1, MM2S, 0)
  aie.shim_dma_allocation @c1(%t1, S2MM, 0)
  aie.shim_dma_allocation @d1(%t1, S2MM, 1)
}
// Another kernel's device, configured at other times, uses every channel of
// tile (0, 0): it takes none of the room on @gemm's tile.
aie.device(npu2) @attention {
  %t0 = aie.tile(0, 0)
  aie.shim_dma_allocation @q0(%t0, MM2S, 0)
  aie.shim_dma_allocation @k0(%t0, MM2S, 1)
  aie.shim_dma_allocation @o0(%t0, S2MM, 0)
  aie.shim_dma_allocation @l0(%t0, S2MM, 1)
}
func.func @eight_pieces_room(%arg0: memref<32x312x4608xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c7 = arith.constant 7 : index
  %c8 = arith.constant 8 : index
  %c52 = arith.constant 52 : index
  %c4608 = arith.constant 4608 : index
  %c1437696 = arith.constant 1437696 : index
  %0 = air.wait_all async
  %1 = scf.for %w = %c0 to %c7 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %2 = scf.for %r = %c0 to %c8 step %c1 iter_args(%u = %t) -> (!air.async.token) {
      %o = arith.muli %r, %c4 : index
      %p = air.channel.put async [%u] @channel_0[] (%arg0[%o, %c0, %c0] [%c1, %c52, %c4608] [%c1437696, %c4608, %c1]) {metadata = @a0} : (memref<32x312x4608xi8>)
      scf.yield %p : !air.async.token
    }
    scf.yield %2 : !air.async.token
  }
  return
}
func.func @eight_pieces_no_room(%arg0: memref<32x312x4608xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c7 = arith.constant 7 : index
  %c8 = arith.constant 8 : index
  %c52 = arith.constant 52 : index
  %c4608 = arith.constant 4608 : index
  %c1437696 = arith.constant 1437696 : index
  %0 = air.wait_all async
  %1 = scf.for %w = %c0 to %c7 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %2 = scf.for %r = %c0 to %c8 step %c1 iter_args(%u = %t) -> (!air.async.token) {
      %o = arith.muli %r, %c4 : index
      %p = air.channel.put async [%u] @channel_0[] (%arg0[%o, %c0, %c0] [%c1, %c52, %c4608] [%c1437696, %c4608, %c1]) {metadata = @a1} : (memref<32x312x4608xi8>)
      scf.yield %p : !air.async.token
    }
    scf.yield %2 : !air.async.token
  }
  return
}

// Another dispatch of the same channel (a func of its own, as a full ELF has
// one per dispatch) runs at other times: it does not take @eight_pieces_room's
// room either.

// CHECK-LABEL: func.func @other_dispatch
func.func @other_dispatch(%arg0: memref<32x312x4608xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c52 = arith.constant 52 : index
  %c4608 = arith.constant 4608 : index
  %c1437696 = arith.constant 1437696 : index
  %0 = air.channel.put async @channel_0[] (%arg0[%c0, %c0, %c0] [%c1, %c52, %c4608] [%c1437696, %c4608, %c1]) {metadata = @a0} : (memref<32x312x4608xi8>)
  return
}

// Two such loops on two channels of one tile, each eight pieces a trip: as
// chains both would hold their eight BDs at once, with the drain's four, 20 of
// 16. The first one decided counts the other at its chain and is unrolled;
// its channel then holds four BDs at most, and the other is kept.

// CHECK-LABEL: func.func @two_long_chains
// CHECK: scf.for
// CHECK-COUNT-8: air.channel.put
// CHECK: scf.yield
// CHECK-NOT: scf.for
// CHECK: return
func.func @two_long_chains(%arg0: memref<32x312x4608xi8>, %arg1: memref<32x312x4608xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c7 = arith.constant 7 : index
  %c8 = arith.constant 8 : index
  %c52 = arith.constant 52 : index
  %c4608 = arith.constant 4608 : index
  %c1437696 = arith.constant 1437696 : index
  %0 = air.wait_all async
  %1 = scf.for %w = %c0 to %c7 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %2 = scf.for %r = %c0 to %c8 step %c1 iter_args(%u = %t) -> (!air.async.token) {
      %o = arith.muli %r, %c4 : index
      %p = air.channel.put async [%u] @channel_0[] (%arg0[%o, %c0, %c0] [%c1, %c52, %c4608] [%c1437696, %c4608, %c1]) {metadata = @a0} : (memref<32x312x4608xi8>)
      scf.yield %p : !air.async.token
    }
    scf.yield %2 : !air.async.token
  }
  %3 = scf.for %w = %c0 to %c7 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %4 = scf.for %r = %c0 to %c8 step %c1 iter_args(%u = %t) -> (!air.async.token) {
      %o = arith.muli %r, %c4 : index
      %p = air.channel.put async [%u] @channel_0[] (%arg1[%o, %c0, %c0] [%c1, %c52, %c4608] [%c1437696, %c4608, %c1]) {metadata = @b0} : (memref<32x312x4608xi8>)
      scf.yield %p : !air.async.token
    }
    scf.yield %4 : !air.async.token
  }
  return
}
