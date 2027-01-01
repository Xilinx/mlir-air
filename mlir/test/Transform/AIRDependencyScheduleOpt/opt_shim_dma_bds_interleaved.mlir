//===- opt_shim_dma_bds_interleaved.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-shim-dma-bds="device=npu2" | FileCheck %s

// Host buffers sent in turn on one channel slot, each from an address that
// moves by a fixed amount every trip, are not unrolled: airrt-to-npu issues
// the loop as one task chaining their descriptors.

air.channel @channel_0 [1, 1]
air.channel @channel_1 [2, 1]

// CHECK-LABEL: func.func @two_buffers
// CHECK: scf.for
// CHECK: air.channel.put {{.*}}@channel_0[] (%arg0
// CHECK: air.channel.put {{.*}}@channel_0[] (%arg1
// CHECK: scf.yield
func.func @two_buffers(%arg0: memref<4096xi8>, %arg1: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c64 : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.put async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// Four buffers, as a block-scaled matmul feeds each K step: two scale rows,
// then two 32x128 tiles stepping along their rows.

// CHECK-LABEL: func.func @four_buffers
// CHECK: scf.for
// CHECK-COUNT-4: air.channel.put {{.*}}@channel_0[%c0{{.*}}, %c0{{.*}}]
// CHECK: scf.yield
func.func @four_buffers(%as: memref<*xi8>, %bs: memref<*xi8>, %a: memref<*xi8>, %b: memref<*xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c4096 = arith.constant 4096 : index
  %c8192 = arith.constant 8192 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c32 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %s = arith.muli %iv, %c256 : index
    %k = arith.muli %iv, %c128 : index
    %p0 = air.channel.put async [%t] @channel_0[%c0, %c0] (%as[%c0, %s] [%c1, %c256] [%c8192, %c1]) {metadata = @airMemcpyId1} : (memref<*xi8>)
    %p1 = air.channel.put async [%p0] @channel_0[%c0, %c0] (%bs[%c0, %s] [%c1, %c256] [%c8192, %c1]) {metadata = @airMemcpyId1} : (memref<*xi8>)
    %p2 = air.channel.put async [%p1] @channel_0[%c0, %c0] (%a[%c0, %k] [%c32, %c128] [%c4096, %c1]) {metadata = @airMemcpyId1} : (memref<*xi8>)
    %p3 = air.channel.put async [%p2] @channel_0[%c0, %c0] (%b[%c0, %k] [%c32, %c128] [%c4096, %c1]) {metadata = @airMemcpyId1} : (memref<*xi8>)
    scf.yield %p3 : !air.async.token
  }
  return
}

// One buffer sent twice a trip is left to the existing folding.

// CHECK-LABEL: func.func @one_buffer
// CHECK-NOT: scf.for
// CHECK: return
func.func @one_buffer(%arg0: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c128 : index
    %o2 = arith.addi %o, %c64 : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.put async [%a] @channel_0[] (%arg0[%o2] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// Transfers on two slots of a bundle are on two shim channels.

// CHECK-LABEL: func.func @two_slots
// CHECK-NOT: scf.for
// CHECK: return
func.func @two_slots(%arg0: memref<4096xi8>, %arg1: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c64 : index
    %a = air.channel.put async [%t] @channel_1[%c0, %c0] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.put async [%a] @channel_1[%c1, %c0] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId2} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// More trips than a descriptor's iteration count holds.

// CHECK-LABEL: func.func @too_many_trips
// CHECK-NOT: scf.for
// CHECK: return
func.func @too_many_trips(%arg0: memref<16384xi8>, %arg1: memref<16384xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c128 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c64 : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<16384xi8>)
    %b = air.channel.put async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<16384xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// An offset that is not linear in the loop variable.

// CHECK-LABEL: func.func @nonlinear
// CHECK-NOT: scf.for
// CHECK: return
func.func @nonlinear(%arg0: memref<4096xi8>, %arg1: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %h = arith.divsi %iv, %c2 : index
    %o = arith.muli %h, %c64 : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.put async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// An outer loop around two such loops on different slots: they stay in one loop,
// each trip issuing both, rather than one loop per slot.

// CHECK-LABEL: func.func @interleaved_loops_together
// CHECK: scf.for
// CHECK-NEXT: scf.for
// CHECK: air.channel.put {{.*}}@channel_1[%c0{{.*}}, %c0{{.*}}] (%arg0
// CHECK: air.channel.put {{.*}}@channel_1[%c0{{.*}}, %c0{{.*}}] (%arg1
// CHECK-NEXT: scf.yield
// CHECK-NEXT: }
// CHECK-NEXT: scf.for
// CHECK: air.channel.put {{.*}}@channel_1[%c1{{.*}}, %c0{{.*}}] (%arg2
// CHECK: air.channel.put {{.*}}@channel_1[%c1{{.*}}, %c0{{.*}}] (%arg3
// CHECK-NOT: scf.for
// CHECK: return
func.func @interleaved_loops_together(%arg0: memref<65536xi8>, %arg1: memref<65536xi8>, %arg2: memref<65536xi8>, %arg3: memref<65536xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c512 = arith.constant 512 : index
  %0 = air.wait_all async
  %1 = scf.for %p = %c0 to %c4 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %base = arith.muli %p, %c512 : index
    %w = air.wait_all async [%t]
    %x = scf.for %iv = %c0 to %c8 step %c1 iter_args(%u = %w) -> (!air.async.token) {
      %o0 = arith.muli %iv, %c64 : index
      %o = arith.addi %base, %o0 : index
      %a = air.channel.put async [%u] @channel_1[%c0, %c0] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<65536xi8>)
      %b = air.channel.put async [%a] @channel_1[%c0, %c0] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<65536xi8>)
      scf.yield %b : !air.async.token
    }
    %y = scf.for %iv = %c0 to %c8 step %c1 iter_args(%u = %w) -> (!air.async.token) {
      %o0 = arith.muli %iv, %c64 : index
      %o = arith.addi %base, %o0 : index
      %a = air.channel.put async [%u] @channel_1[%c1, %c0] (%arg2[%o] [%c64] [%c1]) {metadata = @airMemcpyId2} : (memref<65536xi8>)
      %b = air.channel.put async [%a] @channel_1[%c1, %c0] (%arg3[%o] [%c64] [%c1]) {metadata = @airMemcpyId2} : (memref<65536xi8>)
      scf.yield %b : !air.async.token
    }
    %z = air.wait_all async [%x, %y]
    scf.yield %z : !air.async.token
  }
  return
}

// Each slot in a loop nest of its own: the host waits for a slot's chain
// before the next trip of the loop around it, and the other slot's sends come
// only after the whole nest, so the cores draining the chain could wait for
// them forever. The inner loops are unrolled instead. Each outer loop then
// sends its slot's four transfers in turn every trip and has no loop around
// it, so it is kept as one chain of its own.

// CHECK-LABEL: func.func @own_nests
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK-COUNT-4: air.channel.put {{.*}}@channel_1[%c0{{.*}}, %c0{{.*}}]
// CHECK: scf.yield
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK-COUNT-4: air.channel.put {{.*}}@channel_1[%c1{{.*}}, %c0{{.*}}]
// CHECK: scf.yield
// CHECK-NOT: scf.for
// CHECK: return
func.func @own_nests(%arg0: memref<65536xi8>, %arg1: memref<65536xi8>, %arg2: memref<65536xi8>, %arg3: memref<65536xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c1024 = arith.constant 1024 : index
  %0 = air.wait_all async
  %1 = scf.for %n = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
    %2 = scf.for %m = %c0 to %c2 step %c1 iter_args(%t = %t0) -> (!air.async.token) {
      %o = arith.muli %m, %c64 : index
      %p = arith.muli %n, %c1024 : index
      %a = air.channel.put async [%t] @channel_1[%c0, %c0] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<65536xi8>)
      %b = air.channel.put async [%a] @channel_1[%c0, %c0] (%arg1[%p] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<65536xi8>)
      scf.yield %b : !air.async.token
    }
    scf.yield %2 : !air.async.token
  }
  %3 = scf.for %n = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
    %4 = scf.for %m = %c0 to %c2 step %c1 iter_args(%t = %t0) -> (!air.async.token) {
      %o = arith.muli %m, %c64 : index
      %p = arith.muli %n, %c1024 : index
      %a = air.channel.put async [%t] @channel_1[%c1, %c0] (%arg2[%o] [%c64] [%c1]) {metadata = @airMemcpyId2} : (memref<65536xi8>)
      %b = air.channel.put async [%a] @channel_1[%c1, %c0] (%arg3[%p] [%c64] [%c1]) {metadata = @airMemcpyId2} : (memref<65536xi8>)
      scf.yield %b : !air.async.token
    }
    scf.yield %4 : !air.async.token
  }
  return
}

// Buffers received in turn are left as before.

// CHECK-LABEL: func.func @two_gets
// CHECK-NOT: scf.for
// CHECK: return
func.func @two_gets(%arg0: memref<4096xi8>, %arg1: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c64 : index
    %a = air.channel.get async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.get async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// A transfer repeating its block inside a trip (a stride-0 dimension).

// CHECK-LABEL: func.func @inner_repeat
// CHECK-NOT: scf.for
// CHECK: return
func.func @inner_repeat(%arg0: memref<4096xi8>, %arg1: memref<4096xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c8 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %c64 : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%c0, %o] [%c2, %c64] [%c0, %c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    %b = air.channel.put async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<4096xi8>)
    scf.yield %b : !air.async.token
  }
  return
}

// Each trip moves further than a descriptor's stride reaches.

// CHECK-LABEL: func.func @far_step
// CHECK-NOT: scf.for
// CHECK: return
func.func @far_step(%arg0: memref<16777216xi32>, %arg1: memref<16777216xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %far = arith.constant 4194304 : index
  %0 = air.wait_all async
  %1 = scf.for %iv = %c0 to %c2 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %o = arith.muli %iv, %far : index
    %a = air.channel.put async [%t] @channel_0[] (%arg0[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<16777216xi32>)
    %b = air.channel.put async [%a] @channel_0[] (%arg1[%o] [%c64] [%c1]) {metadata = @airMemcpyId1} : (memref<16777216xi32>)
    scf.yield %b : !air.async.token
  }
  return
}

// Four row blocks of one buffer sent every trip, a block's rows 1179648 words
// apart: wider than a descriptor's stride, so the inner loop cannot fold into
// a dimension and is unrolled. The four pieces then take turns on the channel
// and the outer loop, which re-sends them every trip, is kept for
// airrt-to-npu to issue as one task. Unrolled, it would be 28 tasks where the
// other channels have seven.

// CHECK-LABEL: func.func @pieces_of_one_buffer
// CHECK: scf.for
// CHECK-COUNT-4: air.channel.put {{.*}}@channel_0[] (%arg0
// CHECK: scf.yield
// CHECK-NOT: air.channel.put
// CHECK: return
func.func @pieces_of_one_buffer(%arg0: memref<16x256x4608xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c7 = arith.constant 7 : index
  %c52 = arith.constant 52 : index
  %c4608 = arith.constant 4608 : index
  %c1179648 = arith.constant 1179648 : index
  %0 = air.wait_all async
  %1 = scf.for %cg = %c0 to %c7 step %c1 iter_args(%t = %0) -> (!air.async.token) {
    %2 = scf.for %rb = %c0 to %c4 step %c1 iter_args(%u = %t) -> (!air.async.token) {
      %r = arith.muli %rb, %c4 : index
      %p = air.channel.put async [%u] @channel_0[] (%arg0[%r, %c0, %c0] [%c1, %c52, %c4608] [%c1179648, %c4608, %c1]) {metadata = @airMemcpyId1} : (memref<16x256x4608xi8>)
      scf.yield %p : !air.async.token
    }
    scf.yield %2 : !air.async.token
  }
  return
}
