//===- air_device_to_host_drain_loop.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std -split-input-file | FileCheck %s

// A drain is armed ahead of the inputs, but not ahead of a loop holding a
// drain of its channel: a shim channel retires its drains in order, so the
// drain after the loop stays after it.

// CHECK-LABEL: func.func @drain_after_loop
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inAlloc{{.*}} : !airrt.event
// CHECK: scf.for
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @drainAlloc{{.*}} : !airrt.event
// CHECK: }
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @drainAlloc{{.*}} : !airrt.event
// CHECK: {air.launch_end}

module {
  aie.device(npu1_1col) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @drainAlloc(%t, S2MM, 0)
    aie.shim_dma_allocation @inAlloc(%t, MM2S, 0)
  } {sym_name = "seg0"}
  air.channel @drain [1, 1]
  air.channel @win [1, 1]
  func.func @drain_after_loop(%out: memref<8x64xi32>, %in: memref<8x64xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %ain=%in, %an=%n) : memref<8x64xi32>, memref<8x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %w0 = air.channel.put async  @win[] (%ain[%c0, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 1 : i32, metadata = @inAlloc} : (memref<8x64xi32>)
      %t0 = air.wait_all async
      %lp = scf.for %k = %c0 to %an step %c1_l iter_args(%tk = %t0) -> (!air.async.token) {
        %w = air.channel.put async [%tk] @win[] (%ain[%k, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 2 : i32, metadata = @inAlloc} : (memref<8x64xi32>)
        %d = air.channel.get async [%tk] @drain[] (%aout[%k, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 3 : i32, metadata = @drainAlloc} : (memref<8x64xi32>)
        %y = air.wait_all async [%w, %d]
        scf.yield %y : !air.async.token
      }
      %dl = air.channel.get async [%lp] @drain[] (%aout[%c0, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 4 : i32, metadata = @drainAlloc} : (memref<8x64xi32>)
      %e = air.wait_all async [%w0, %lp, %dl] {air.launch_end}
      %s = air.segment @seg0 async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @h async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %gk = air.channel.get async [%tok]  @win[] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 2>)
          %pk = air.channel.put async [%gk]  @drain[] (%a[] [] []) {id = 6 : i32} : (memref<64xi32, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The same with a loop of drains only: it is no input, and still holds drains
// of the channel, so the drain after it stays after it.

// CHECK-LABEL: func.func @drain_after_drain_loop
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @inAlloc{{.*}} : !airrt.event
// CHECK: scf.for
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @drainAlloc{{.*}} : !airrt.event
// CHECK: }
// CHECK: airrt.dma_memcpy_nd({{.*}}metadata = @drainAlloc{{.*}} : !airrt.event
// CHECK: {air.launch_end}

module {
  aie.device(npu1_1col) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @drainAlloc(%t, S2MM, 0)
    aie.shim_dma_allocation @inAlloc(%t, MM2S, 0)
  } {sym_name = "seg0"}
  air.channel @drain [1, 1]
  air.channel @win [1, 1]
  func.func @drain_after_drain_loop(%out: memref<8x64xi32>, %in: memref<8x64xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %ain=%in, %an=%n) : memref<8x64xi32>, memref<8x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %w0 = air.channel.put async  @win[] (%ain[%c0, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 1 : i32, metadata = @inAlloc} : (memref<8x64xi32>)
      %t0 = air.wait_all async
      %lp = scf.for %k = %c0 to %an step %c1_l iter_args(%tk = %t0) -> (!air.async.token) {
        %d = air.channel.get async [%tk] @drain[] (%aout[%k, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 3 : i32, metadata = @drainAlloc} : (memref<8x64xi32>)
        scf.yield %d : !air.async.token
      }
      %dl = air.channel.get async [%lp] @drain[] (%aout[%c0, %c0] [%c1_l, %c64] [%c64, %c1_l]) {id = 4 : i32, metadata = @drainAlloc} : (memref<8x64xi32>)
      %e = air.wait_all async [%w0, %lp, %dl] {air.launch_end}
      %s = air.segment @seg0 async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @h async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          }
          %gk = air.channel.get async [%tok]  @win[] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 2>)
          %pk = air.channel.put async [%gk]  @drain[] (%a[] [] []) {id = 6 : i32} : (memref<64xi32, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }
}
