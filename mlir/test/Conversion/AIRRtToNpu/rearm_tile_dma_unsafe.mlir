//===- rearm_tile_dma_unsafe.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -airrt-to-npu="output-elf=true" %s -split-input-file -verify-diagnostics | FileCheck %s

// Devices whose finite tasks cannot be re-armed safely are left as they are,
// with a warning: their second dispatch on one hardware context hangs. (And
// one that can, though a circular chain shares its lock.)

// A finite MM2S task on a core tile drains data the core produces, and a core
// may produce before the run starts.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK-NOT: aiex.npu.push_queue
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) MM2S 0 are not re-armed (a core-tile MM2S channel may hold its core's output)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm, repeat_count = 3)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%out_empty, Release, %c1)
      aie.next_bd ^end
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}

// -----

// The circular MM2S chain only releases in_empty, which the finite S2MM tasks
// acquire, and waits on out_full, which nothing here releases: once the run
// completed it holds no credit of in_empty and cannot run, so the S2MM tasks
// are re-armed and in_empty is set back to 3 (which also returns the credit
// the configured first task took before its channel was reset).
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK: aiex.dma_channel_reset(%{{.*}}, S2MM, 0)
// CHECK: aiex.set_lock(%{{.*}}, %c3_i32)
// CHECK: aiex.npu.push_queue(0, 2, S2MM : 0) bd_id %{{.*}} repeat
// CHECK: aiex.npu.push_queue(0, 2, S2MM : 0) bd_id %{{.*}} repeat
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^out
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}

// -----

// The circular MM2S waits on no lock at all: it can run between two runs.
// Not re-armed.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) S2MM 0 are not re-armed (a lock it takes is released by a circular channel that can move data between two runs)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm)
    ^out:
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^out
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}


// -----

// The circular MM2S gives back out_full, the lock it waits on, itself: it can
// run between two runs. Not re-armed.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) S2MM 0 are not re-armed (a lock it takes is released by a circular channel that can move data between two runs)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^again
    ^again:
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 10 : i32}
      aie.use_lock(%out_full, Release, %c1)
      aie.next_bd ^out
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}


// -----

// The same, but the core releases out_full, which the circular MM2S waits
// on: the core can let it run between two runs, and the in_empty it then
// releases would be lost to the reset. Not re-armed.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) S2MM 0 are not re-armed (a lock it takes is released by a circular channel that can move data between two runs)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^out
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      %c1_0 = arith.constant 1 : i32
      aie.use_lock(%out_empty, AcquireGreaterEqual, %c1_0)
      aie.use_lock(%out_full, Release, %c1_0)
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}

// -----

// in_empty released by a circular S2MM of the core tile, which data from
// outside the control code can drive between two runs. Not re-armed.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) S2MM 0 are not re-armed (a lock it takes is released by a circular channel that can move data between two runs)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm)
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.next_bd ^out
    ^s2mm:
      %3 = aie.dma_start(S2MM, 1, ^back, ^first)
    ^back:
      aie.use_lock(%out_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 9 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^back
    ^first:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}

// -----

// A zero-init lock a finite memtile task takes, released by a circular S2MM
// chain a core feeds: the core may send before the re-arm, the chain
// releases the lock, and resetting the finite task would drop that credit.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK-NOT: aiex.npu.push_queue
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 1) MM2S 0 are not re-armed (a lock it takes is released by a circular channel that can move data between two runs)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %mt = aie.tile(0, 1)
    %t = aie.tile(0, 2)
    aie.flow(%t, DMA : 0, %mt, DMA : 0)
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

// -----

// As above, with the core queueing its MM2S tasks itself: the warning names
// that channel as such.
// CHECK-LABEL: aie.runtime_sequence @ctrl
// CHECK-NOT: aiex.dma_channel_reset
// CHECK-NOT: aiex.npu.push_queue
// CHECK: aiex.dma_configure_task_for @feedIn

module {
  // expected-warning @+1 {{finite DMA tasks of tile (0, 2) S2MM 0 are not re-armed (a lock it takes starts above zero and a channel its core queues uses it too)}}
  aie.device(npu3) @seg {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @feedIn(%shim, MM2S, 0)
    %t = aie.tile(0, 2)
    %x = aie.buffer(%t) : memref<64xi8>
    %w0 = aie.buffer(%t) : memref<64xi8>
    %w1 = aie.buffer(%t) : memref<64xi8>
    %y = aie.buffer(%t) : memref<64xi8>
    %in_empty = aie.lock(%t, 0) {init = 3 : i32}
    %in_full = aie.lock(%t, 1) {init = 0 : i32}
    %out_empty = aie.lock(%t, 2) {init = 1 : i32}
    %out_full = aie.lock(%t, 3) {init = 0 : i32}
    %mem = aie.mem(%t) {
      %c1 = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^out, ^s2mm) {core_pushes}
    ^out:
      aie.use_lock(%out_full, AcquireGreaterEqual, %c1)
      aie.dma_bd(%y : memref<64xi8> offset = 0 len = 64) {bd_id = 8 : i32}
      aie.use_lock(%in_empty, Release, %c1)
      aie.next_bd ^out
    ^s2mm:
      %1 = aie.dma_start(S2MM, 0, ^x, ^weights)
    ^x:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%x : memref<64xi8> offset = 0 len = 64) {bd_id = 0 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^weights:
      %2 = aie.dma_start(S2MM, 0, ^w0, ^end, repeat_count = 767)
    ^w0:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w0 : memref<64xi8> offset = 0 len = 64) {bd_id = 1 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^w1
    ^w1:
      aie.use_lock(%in_empty, AcquireGreaterEqual, %c1)
      aie.dma_bd(%w1 : memref<64xi8> offset = 0 len = 64) {bd_id = 2 : i32}
      aie.use_lock(%in_full, Release, %c1)
      aie.next_bd ^end
    ^end:
      aie.end
    }
    %core = aie.core(%t) {
      aie.end
    } {link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @ctrl(%arg0: memref<64xi8>) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %feed = arith.constant 4 : i32
    %f = airrt.dma_memcpy_nd(%feed, %c0_i64, %c0_i64, %arg0[%c0_i64, %c0_i64, %c0_i64, %c0_i64], [%c1_i64, %c1_i64, %c1_i64, %c64_i64], [%c0_i64, %c0_i64, %c0_i64, %c1_i64]) {metadata = @feedIn} : (i32, i64, i64, memref<64xi8>) : !airrt.event
    airrt.wait_all %f {"air.launch_end"}
    %p = airrt.segment_load "seg" : i64
    return
  }
}
