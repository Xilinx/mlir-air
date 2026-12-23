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

// -----

air.channel @s [1, 2] {channel_type = "npu_core_stream"}
func.func @bundle_without_indices() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c1) {
    // expected-error @+1 {{needs channel indices: @s is a bundle of 2}}
    %w = air.channel.stream_get @s[] : !air.stream
  }
  return
}

// -----

air.channel @s [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream"}
func.func @broadcast_without_indices() {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c4) {
    // expected-error @+1 {{needs channel indices: @s broadcasts to 4 destinations}}
    %w = air.channel.stream_get @s[] : !air.stream
  }
  return
}

// -----

// A receiving end of a broadcast names one of its destinations.
air.channel @w [1, 1] {broadcast_shape = [1, 4], channel_type = "npu_core_stream"}
func.func @broadcast_destination_range() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c1) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    // expected-error @+1 {{channel index 1 is 4, out of the range [0, 4)}}
    %w = air.channel.stream_get @w[%c0, %c4] : !air.stream
  }
  return
}

// -----

air.channel @o [1, 2] {channel_type = "npu_core_stream"}
func.func @bundle_range() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%tx, %ty) in (%hx = %c1, %hy = %c1) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    // expected-error @+1 {{channel index 1 is 2, out of the range [0, 2)}}
    %o = air.channel.stream_put @o[%c0, %c2] : !air.stream
  }
  return
}
