//===- single_herd_shared_l1_dma_owner.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Owner-tile selection for an intra-herd shared L1 buffer that is read out by
// a DMA. A single air.herd has two cores: core ty==1 WRITES a segment-scope L1
// buffer via an opaque external kernel call, and the lead core (ty==0) reads
// it out through an air.channel.put, which lowers to an MM2S DMA BD in that
// tile's aie.mem. They hand the buffer over with counting tokens. A UseLockOp
// inside an aie.mem/BD block may only access a lock on its OWN tile
// (AccessesLocalLocks), whereas a UseLockOp inside a core may access a
// neighbor's lock. Therefore the shared buffer's owner tile MUST be the tile
// that hosts the buffer's DMA accessor (the channel.put), otherwise the DMA BD
// references a cross-tile lock and verification fails with "can only access a
// lock in the same tile".
//
// Here the lead (ty==0, tile_0_2) carries the DMA, so the shared buffer and
// its tokens' locks land on tile_0_2 and the aie.mem BD acquires/releases them
// locally. air-dependency runs first, as in aircc: it chains the acquire, the
// put and the release, which moves the put's acquire and release to its BD.

// RUN: air-opt %s -air-dependency -air-to-aie='device=npu2 row-offset=2 test-patterns=to-aie-mlir,after-lower-memcpy' | FileCheck %s

// CHECK-DAG: %[[LEAD:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%[[LEAD]], {{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%[[LEAD]], {{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[SHARED_BUF:.*]] = aie.buffer(%[[LEAD]]) {{.*}}sym_name = "shared_l1{{.*}}"{{.*}} : memref<8xbf16, 2 : i32>

// The DMA BD that reads the shared buffer out lives in the OWNER tile's aie.mem
// and acquires/releases the tokens' locks (all same-tile -> legal).
// CHECK: aie.mem(%[[LEAD]])
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[SHARED_BUF]]
// CHECK: aie.use_lock(%[[EMPTY]], Release

module {
  air.channel @out_chan [1]
  func.func private @ext_write(memref<8xbf16, 2 : i32>) attributes {llvm.emit_c_interface}
  func.func @single_herd_shared_l1_dma_owner(%arg0: memref<128xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) args(%host=%arg0) : memref<128xbf16> {
      %c8 = arith.constant 8 : index
      %c1_g = arith.constant 1 : index
      air.channel.get @out_chan[] (%host[] [%c8] [%c1_g]) : (memref<128xbf16>)
      air.segment @seg {
        %shared = memref.alloc() : memref<8xbf16, 2 : i32>
        %full = air.token.alloc %shared : memref<8xbf16, 2 : i32>
        %empty = air.token.alloc %shared init(1) : memref<8xbf16, 2 : i32>
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        air.herd @col tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%sbuf=%shared, %f=%full, %e=%empty) : memref<8xbf16, 2 : i32>, !air.token, !air.token attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          // Core ty==1 writes the shared buffer via an opaque external kernel;
          // the lead (ty==0) reads it out via a channel.put (-> MM2S DMA in
          // tile_0_2's aie.mem).
          scf.index_switch %ty
          case 0 {
            air.token.acquire %f
            air.channel.put @out_chan[] (%sbuf[] [] []) : (memref<8xbf16, 2 : i32>)
            air.token.release %e
            scf.yield
          }
          default {
            air.token.acquire %e
            func.call @ext_write(%sbuf) : (memref<8xbf16, 2 : i32>) -> ()
            air.token.release %f
            scf.yield
          }
        }
      }
    }
    return
  }
}
