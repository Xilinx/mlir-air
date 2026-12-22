//===- rearm_tile_dma_zero_init_shared.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" %s | FileCheck %s

// A memtile MM2S channel sends %p once, before a loop that sends %m three
// times: two finite tasks. The circular S2MM chain that fills %m releases
// %m_full, which the finite tasks acquire. The lock starts at zero, a
// completed run gave its credits back, and the chain moves only what the
// shim sends (data the control code queues), so nothing releases it between
// two runs: the channels are re-armed and %m_full is left as it is (setting
// it could race the circular chain).

// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-DAG: aiex.dma_channel_reset(%{{.*}}, S2MM, 1)
// CHECK-DAG: aiex.dma_channel_reset(%{{.*}}, MM2S, 0)
// CHECK-NOT: aiex.set_lock(%m_
// CHECK: aiex.set_lock(%p_empty, %c1_i32)
// CHECK: aiex.set_lock(%p_full, %c0_i32)
// CHECK-NOT: aiex.set_lock
// CHECK: aiex.npu.push_queue(0, 1, S2MM : 1)
// CHECK: aiex.npu.push_queue(0, 1, MM2S : 0) bd_id %{{.*}} repeat %c0
// CHECK: aiex.npu.push_queue(0, 1, MM2S : 0) bd_id %{{.*}} repeat %c2

module {
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %mt = aie.tile(0, 1)
    aie.flow(%shim, DMA : 0, %mt, DMA : 0)
    %m = aie.buffer(%mt) : memref<64xi8>
    %p = aie.buffer(%mt) : memref<64xi8>
    %m_empty = aie.lock(%mt, 0) {init = 1 : i32, sym_name = "m_empty"}
    %m_full = aie.lock(%mt, 1) {init = 0 : i32, sym_name = "m_full"}
    %p_empty = aie.lock(%mt, 2) {init = 1 : i32, sym_name = "p_empty"}
    %p_full = aie.lock(%mt, 3) {init = 0 : i32, sym_name = "p_full"}
    %mem = aie.memtile_dma(%mt) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^fill, ^pfill)
    ^fill:
      aie.use_lock(%m_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%m : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%m_full, Release, %c1)
      aie.next_bd ^fill
    ^pfill:
      %1 = aie.dma_start(S2MM, 1, ^pf, ^send)
    ^pf:
      aie.use_lock(%p_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%p : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%p_full, Release, %c1)
      aie.next_bd ^end
    ^send:
      %2 = aie.dma_start(MM2S, 0, ^sp, ^loop)
    ^sp:
      aie.use_lock(%p_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%p : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%p_empty, Release, %c1)
      aie.next_bd ^end
    ^loop:
      %3 = aie.dma_start(MM2S, 0, ^sm, ^end, repeat_count = 2)
    ^sm:
      aie.use_lock(%m_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%m : memref<64xi8> offset = 0 len = 64) {bd_id = 3 : i32}
      aie.use_lock(%m_empty, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %c4_i32 = arith.constant 4 : i32
    %p = airrt.segment_load "seg" : i64
    %0 = airrt.dma_memcpy_nd(%c4_i32, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %0
    return
  }
}
