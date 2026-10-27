//===- air_channel_core_stream_invalid.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{core_port is only meaningful on an "npu_core_stream" channel}}
air.channel @dma [] {channel_type = "npu_dma_stream", core_port = 0}

// -----

air.channel @dma [1, 1] {channel_type = "npu_dma_stream"}
func.func @wrong_type() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c1) {
    // expected-error @+1 {{needs a channel of channel_type "npu_core_stream", got "npu_dma_stream"}}
    %w = air.channel.stream_get @dma[%tx, %ty] : !air.stream
  }
  return
}

// -----

air.channel @s [1, 1] {channel_type = "npu_core_stream"}
func.func @outside_herd() {
  %c1 = arith.constant 1 : index
  air.segment @seg {
    %c0 = arith.constant 0 : index
    // expected-error @+1 {{must be inside an air.herd}}
    %w = air.channel.stream_get @s[%c0, %c0] : !air.stream
  }
  return
}

// -----

air.channel @s [1, 1] {channel_type = "npu_core_stream"}
func.func @rank() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c1) {
    // expected-error @+1 {{expected 2 channel indices, got 1}}
    %w = air.channel.stream_put @s[%tx] : !air.stream
  }
  return
}
