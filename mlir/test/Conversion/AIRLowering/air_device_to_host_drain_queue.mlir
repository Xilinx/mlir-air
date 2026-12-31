//===- air_device_to_host_drain_queue.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std | FileCheck %s

// Drains are armed ahead of the inputs that drive their producers, but a shim
// channel's task queue holds four tasks on npu2, and a push to a full queue is
// dropped. airrt-to-npu does not reorder drains kept in order with their feeds
// (air.preserve_shim_dma_order), so air-to-std caps them here. Five such drains
// of one channel, each after its job's input: the first four are armed ahead
// of the first input; the fifth stays after its input, behind a wait for the
// first, and the launch end waits for the rest.
// CHECK-LABEL: func.func @queue
// CHECK: %[[D0:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK: %[[D1:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK: %[[D2:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK: %[[D3:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ
// CHECK: airrt.wait_all %[[D0]]
// CHECK-NEXT: %[[D4:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK: airrt.wait_all {{.*}}%[[D1]], %[[D2]], %[[D3]], %[[D4]] {air.launch_end}

// Two symbols on one shim channel share its queue: the fifth of their drains
// waits for the first, as on one symbol.
// CHECK-LABEL: func.func @two_symbols
// CHECK: %[[A0:.*]] = airrt.dma_memcpy_nd({{.*}}metadata = @drainA
// CHECK-COUNT-3: airrt.dma_memcpy_nd({{.*}}metadata = @drain{{A|B}}
// CHECK: airrt.wait_all %[[A0]]
// CHECK-NEXT: airrt.dma_memcpy_nd({{.*}}metadata = @drainA

// The same drains without air.preserve_shim_dma_order: airrt-to-npu bounds
// those itself, so all five are armed ahead of the inputs, with no wait.
// CHECK-LABEL: func.func @unpaced
// CHECK-COUNT-5: airrt.dma_memcpy_nd({{.*}}metadata = @drainQ
// CHECK-NOT: airrt.wait_all
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inQ

module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @drainQ(%t, S2MM, 0)
    aie.shim_dma_allocation @inQ(%t, MM2S, 0)
    aie.shim_dma_allocation @drainA(%t, S2MM, 1)
    aie.shim_dma_allocation @drainB(%t, S2MM, 1)
  } {sym_name = "segq"}
  air.channel @dq [1, 1]
  air.channel @wq [1, 1]
  func.func @queue(%out: memref<5x64xi32>, %in: memref<5x64xi32>) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %ain=%in) : memref<5x64xi32>, memref<5x64xi32> {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0k = arith.constant 0 : index
      %w0 = air.channel.put async  @wq[] (%ain[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 10 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d0 = air.channel.get async  @dq[] (%aout[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 20 : i32, metadata = @drainQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c1k = arith.constant 1 : index
      %w1 = air.channel.put async  @wq[] (%ain[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 11 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d1 = air.channel.get async  @dq[] (%aout[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 21 : i32, metadata = @drainQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c2k = arith.constant 2 : index
      %w2 = air.channel.put async  @wq[] (%ain[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 12 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d2 = air.channel.get async  @dq[] (%aout[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 22 : i32, metadata = @drainQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c3k = arith.constant 3 : index
      %w3 = air.channel.put async  @wq[] (%ain[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 13 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d3 = air.channel.get async  @dq[] (%aout[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 23 : i32, metadata = @drainQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c4k = arith.constant 4 : index
      %w4 = air.channel.put async  @wq[] (%ain[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 14 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d4 = air.channel.get async  @dq[] (%aout[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 24 : i32, metadata = @drainQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %e = air.wait_all async [%w0, %d0, %w1, %d1, %w2, %d2, %w3, %d3, %w4, %d4] {air.launch_end}
      %s = air.segment @segq async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @hq async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %gk = air.channel.get async [%tok]  @wq[] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 2>)
          %pk = air.channel.put async [%gk]  @dq[] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }

  func.func @two_symbols(%out: memref<5x64xi32>, %in: memref<5x64xi32>) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %ain=%in) : memref<5x64xi32>, memref<5x64xi32> {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0k = arith.constant 0 : index
      %w0 = air.channel.put async  @wq[] (%ain[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 10 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d0 = air.channel.get async  @dq[] (%aout[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 20 : i32, metadata = @drainA, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c1k = arith.constant 1 : index
      %w1 = air.channel.put async  @wq[] (%ain[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 11 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d1 = air.channel.get async  @dq[] (%aout[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 21 : i32, metadata = @drainB, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c2k = arith.constant 2 : index
      %w2 = air.channel.put async  @wq[] (%ain[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 12 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d2 = air.channel.get async  @dq[] (%aout[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 22 : i32, metadata = @drainA, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c3k = arith.constant 3 : index
      %w3 = air.channel.put async  @wq[] (%ain[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 13 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d3 = air.channel.get async  @dq[] (%aout[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 23 : i32, metadata = @drainB, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %c4k = arith.constant 4 : index
      %w4 = air.channel.put async  @wq[] (%ain[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 14 : i32, metadata = @inQ, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %d4 = air.channel.get async  @dq[] (%aout[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 24 : i32, metadata = @drainA, air.preserve_shim_dma_order} : (memref<5x64xi32>)
      %e = air.wait_all async [%w0, %d0, %w1, %d1, %w2, %d2, %w3, %d3, %w4, %d4] {air.launch_end}
      %s = air.segment @segq async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @hq async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %gk = air.channel.get async [%tok]  @wq[] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 2>)
          %pk = air.channel.put async [%gk]  @dq[] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }
  func.func @unpaced(%out: memref<5x64xi32>, %in: memref<5x64xi32>) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %ain=%in) : memref<5x64xi32>, memref<5x64xi32> {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c0k = arith.constant 0 : index
      %w0 = air.channel.put async  @wq[] (%ain[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 10 : i32, metadata = @inQ} : (memref<5x64xi32>)
      %d0 = air.channel.get async  @dq[] (%aout[%c0k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 20 : i32, metadata = @drainQ} : (memref<5x64xi32>)
      %c1k = arith.constant 1 : index
      %w1 = air.channel.put async  @wq[] (%ain[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 11 : i32, metadata = @inQ} : (memref<5x64xi32>)
      %d1 = air.channel.get async  @dq[] (%aout[%c1k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 21 : i32, metadata = @drainQ} : (memref<5x64xi32>)
      %c2k = arith.constant 2 : index
      %w2 = air.channel.put async  @wq[] (%ain[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 12 : i32, metadata = @inQ} : (memref<5x64xi32>)
      %d2 = air.channel.get async  @dq[] (%aout[%c2k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 22 : i32, metadata = @drainQ} : (memref<5x64xi32>)
      %c3k = arith.constant 3 : index
      %w3 = air.channel.put async  @wq[] (%ain[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 13 : i32, metadata = @inQ} : (memref<5x64xi32>)
      %d3 = air.channel.get async  @dq[] (%aout[%c3k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 23 : i32, metadata = @drainQ} : (memref<5x64xi32>)
      %c4k = arith.constant 4 : index
      %w4 = air.channel.put async  @wq[] (%ain[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 14 : i32, metadata = @inQ} : (memref<5x64xi32>)
      %d4 = air.channel.get async  @dq[] (%aout[%c4k, %c0] [%c1_1, %c64] [%c64, %c1_1]) {id = 24 : i32, metadata = @drainQ} : (memref<5x64xi32>)
      %e = air.wait_all async [%w0, %d0, %w1, %d1, %w2, %d2, %w3, %d3, %w4, %d4] {air.launch_end}
      %s = air.segment @segq async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @hq async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %gk = air.channel.get async [%tok]  @wq[] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 2>)
          %pk = air.channel.put async [%gk]  @dq[] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }
}
