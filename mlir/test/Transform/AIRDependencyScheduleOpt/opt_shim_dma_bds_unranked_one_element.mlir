//===- opt_shim_dma_bds_unranked_one_element.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-shim-dma-bds="device=npu2" | FileCheck %s

// One element of an unranked memref, at an offset, keeps its pattern: it is
// not the whole memref. A ranked memref read whole drops its pattern.

// CHECK-LABEL: func.func @one_element
// CHECK: air.channel.put {{.*}} @channel_0[] (%arg0[%c65536{{.*}}] [%c1{{.*}}] [%c1{{.*}}])
// CHECK: air.channel.put {{.*}} @channel_1[] (%arg0[] [] [])
// CHECK: air.channel.put {{.*}} @channel_2[] (%arg1[] [] [])

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  func.func @one_element(%arg0: memref<*xf32>, %arg1: memref<4096xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %c65536 = arith.constant 65536 : index
    %0 = air.channel.put async @channel_0[] (%arg0[%c65536] [%c1] [%c1]) {metadata = @airMemcpyId1} : (memref<*xf32>)
    %1 = air.channel.put async @channel_1[] (%arg0[%c0] [%c1] [%c1]) {metadata = @airMemcpyId2} : (memref<*xf32>)
    %2 = air.channel.put async @channel_2[] (%arg1[%c0] [%c4096] [%c1]) {metadata = @airMemcpyId3} : (memref<4096xf32>)
    return
  }
}
