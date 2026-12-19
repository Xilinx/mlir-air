//===- air_to_async_no_memref_ops.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-async | FileCheck %s

// The lowering creates memref, arith and func ops, also in a module that has
// none of its own.

// CHECK: memref.global "private" @channel_0 : memref<1x1xi64> = dense<0>
// CHECK-LABEL: func.func @put_only
// CHECK: memref.get_global @channel_0
// CHECK: call @air_channel_put_
air.channel @channel_0 [1]
func.func @put_only(%arg0 : memref<8xf32>) {
  air.channel.put @channel_0[] (%arg0[] [] []) : (memref<8xf32>)
  return
}
