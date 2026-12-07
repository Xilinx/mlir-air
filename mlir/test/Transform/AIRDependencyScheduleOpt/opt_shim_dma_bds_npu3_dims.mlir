//===- opt_shim_dma_bds_npu3_dims.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-shim-dma-bds="device=npu3" | FileCheck %s

// An AIE4 shim BD has four address dimensions, but a host transfer reaches it
// through airrt.dma_memcpy_nd, which carries four entries including the
// repeat. The loops fold into at most three address dimensions plus the
// repeat, never five entries.

// CHECK-LABEL: func.func @repeat_of_four_dims
// CHECK: air.channel.put {{.*}} @channel_0[] (%arg0[%c0{{.*}}, %c0{{.*}}, %c0{{.*}}, %c0{{.*}}] [%c2{{.*}}, %c1{{.*}}, %c2048{{.*}}, %c256{{.*}}] [%c0{{.*}}, %c0{{.*}}, %c512{{.*}}, %c1{{.*}}])
// CHECK-NOT: air.channel.put

module {
  air.channel @channel_0 [1, 1]
  func.func @repeat_of_four_dims(%arg0: memref<4x8x64x512xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %c2048 = arith.constant 2048 : index
    %c16384 = arith.constant 16384 : index
    %c262144 = arith.constant 262144 : index
    %c32768 = arith.constant 32768 : index
    %c512 = arith.constant 512 : index
    %0 = air.wait_all async
    %1 = scf.for %r = %c0 to %c2 step %c1 iter_args(%t0 = %0) -> (!air.async.token) {
      %2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%t1 = %t0) -> (!air.async.token) {
        %3 = scf.for %j = %c0 to %c8 step %c1 iter_args(%t2 = %t1) -> (!air.async.token) {
          %put = air.channel.put async [%t2] @channel_0[] (%arg0[%i, %j, %c0, %c0] [%c1, %c1, %c64, %c256] [%c262144, %c32768, %c512, %c1]) {metadata = @airMemcpyId7} : (memref<4x8x64x512xbf16>)
          scf.yield %put : !air.async.token
        }
        scf.yield %3 : !air.async.token
      }
      scf.yield %2 : !air.async.token
    }
    return
  }
}
