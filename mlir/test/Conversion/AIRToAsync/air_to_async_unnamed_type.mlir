//===- air_to_async_unnamed_type.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-async -verify-diagnostics -split-input-file

// A transfer is lowered to a runtime function named after its operand types;
// an element type with no name in it is reported, not lowered.

air.channel @channel_0 [1]
func.func @complex_put(%arg0 : memref<8xcomplex<f32>>) {
  // expected-error@+1 {{has type 'memref<8xcomplex<f32>>', which no runtime function is named for}}
  air.channel.put @channel_0[] (%arg0[] [] []) : (memref<8xcomplex<f32>>)
  return
}

// -----

// An L1 buffer of such a type is fine: its allocation is not a call.
func.func @complex_alloc() {
  %0 = memref.alloc() : memref<8xcomplex<f32>, 2>
  memref.dealloc %0 : memref<8xcomplex<f32>, 2>
  return
}
