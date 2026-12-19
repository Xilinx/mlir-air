//===- air_specialize_channel_broadcast_sync_put.mlir ----------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-specialize-dma-broadcast -verify-diagnostics

// A put with a run-time index along the specialized dimension is dispatched to
// the specialized channels through an scf.if chain that returns its token, so
// a put without one cannot be specialized.

air.channel @Bcast [2, 1] {broadcast_shape = [2, 4]}
func.func @f(%arg0: memref<64xbf16>, %i: index) {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{puts to broadcast channel @Bcast with a run-time index, so it must be async}}
  air.channel.put @Bcast[%i, %c0] (%arg0[] [] []) : (memref<64xbf16>)
  return
}
