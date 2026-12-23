//===- air_channel_invalid.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{visibility expected to be one of}}
air.channel @bad_visibility [] {sym_visibility = "invalid"}

// -----

// -----

// Test: rank mismatch between size and broadcast_shape.
// expected-error @+1 {{'air.channel' op bundle rank should match broadcast_shape rank}}
air.channel @rank_mismatch [2, 2] {broadcast_shape = [4, 4, 4]}

// -----

// Test: broadcast_shape smaller than size (shrinking is invalid).
// expected-error @+1 {{'air.channel' op broadcast_shape[0] (1) must be >= size[0] (2): broadcasting cannot shrink a dimension}}
air.channel @shrink [2, 2] {broadcast_shape = [1, 2]}

// -----

// Test: size is not 1 and not equal to broadcast_shape (NumPy rule violation).
// expected-error @+1 {{'air.channel' op size[0] (2) is not compatible with broadcast_shape[0] (8): size must be 1 or equal to broadcast_shape (NumPy broadcasting rules)}}
air.channel @bad_broadcast [2, 2] {broadcast_shape = [8, 2]}

// -----

// Test: violation in second dimension.
// expected-error @+1 {{'air.channel' op size[1] (3) is not compatible with broadcast_shape[1] (4): size must be 1 or equal to broadcast_shape (NumPy broadcasting rules)}}
air.channel @bad_dim1 [1, 3] {broadcast_shape = [1, 4]}

// -----

// Test: 3D channel with broadcasting violation.
// expected-error @+1 {{'air.channel' op size[2] (3) is not compatible with broadcast_shape[2] (4): size must be 1 or equal to broadcast_shape (NumPy broadcasting rules)}}
air.channel @bad_3d [2, 1, 3] {broadcast_shape = [2, 4, 4]}

// -----

// Test: valid broadcasting (positive test - should pass with no errors).
air.channel @valid_broadcast [1, 4] {broadcast_shape = [4, 4]}

// -----

// Test: valid 3D broadcasting (positive test).
air.channel @valid_3d [2, 1, 4] {broadcast_shape = [2, 4, 4]}

// -----

// Test: valid all-ones size broadcasting (positive test).
air.channel @valid_all_ones [1, 1] {broadcast_shape = [4, 4]}

// -----

// Test: channel.put with scf.for induction variable as channel bundle index.
air.channel @temporal_put [2, 1]
func.func @channel_put_temporal_for_iv(%m: memref<64xi32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %c2 step %c1 {
    // expected-error @+1 {{'air.channel.put' op channel index 0 is an scf.for induction variable; channel bundle indices must not be temporal scf.for induction variables}}
    air.channel.put @temporal_put[%iv, %c0] (%m[] [] []) : (memref<64xi32>)
  }
  return
}

// -----

// Test: channel.get with scf.for induction variable as channel bundle index.
air.channel @temporal_get [2, 1]
func.func @channel_get_temporal_for_iv(%m: memref<64xi32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %c2 step %c1 {
    // expected-error @+1 {{'air.channel.get' op channel index 0 is an scf.for induction variable; channel bundle indices must not be temporal scf.for induction variables}}
    air.channel.get @temporal_get[%iv, %c0] (%m[] [] []) : (memref<64xi32>)
  }
  return
}

// -----

// Test: unsupported channel_type string is rejected by the verifier.
// expected-error @+1 {{'air.channel' op unsupported channel_type "ddr_stream"; expected one of "npu_dma_stream", "npu_dma_packet", "npu_cascade", "npu_mmio", "npu_core_stream", or "gpu_symmetric_heap"}}
air.channel @bad_chan_type [] {channel_type = "ddr_stream"}

// -----

// Test: mmio channel put source must be in L3 (memory_space=0).
air.channel @mmio_bad_put [] {channel_type = "npu_mmio"}
func.func @mmio_put_wrong_memspace(%m: memref<8xi32, 2>) {
  // expected-error @+1 {{'air.channel.put' op channel_type="npu_mmio" put source must be in L3 (memory_space=0), got memory_space=2}}
  air.channel.put @mmio_bad_put[] (%m[] [] []) : (memref<8xi32, 2>)
  return
}

// -----

// Test: mmio channel get destination must be in L1 (memory_space=2).
air.channel @mmio_bad_get [] {channel_type = "npu_mmio"}
func.func @mmio_get_wrong_memspace(%m: memref<8xi32, 1>) {
  // expected-error @+1 {{'air.channel.get' op channel_type="npu_mmio" get destination must be in L1 (memory_space=2), got memory_space=1}}
  air.channel.get @mmio_bad_get[] (%m[] [] []) : (memref<8xi32, 1>)
  return
}

// -----

// Test: mmio put with L2 source is also rejected (only L3 is allowed).
air.channel @mmio_bad_put_l2 [] {channel_type = "npu_mmio"}
func.func @mmio_put_l2(%m: memref<8xi32, 1>) {
  // expected-error @+1 {{'air.channel.put' op channel_type="npu_mmio" put source must be in L3 (memory_space=0), got memory_space=1}}
  air.channel.put @mmio_bad_put_l2[] (%m[] [] []) : (memref<8xi32, 1>)
  return
}

// -----

// Test: mmio get with L3 destination is rejected (only L1 is allowed).
air.channel @mmio_bad_get_l3 [] {channel_type = "npu_mmio"}
func.func @mmio_get_l3(%m: memref<8xi32>) {
  // expected-error @+1 {{'air.channel.get' op channel_type="npu_mmio" get destination must be in L1 (memory_space=2), got memory_space=0}}
  air.channel.get @mmio_bad_get_l3[] (%m[] [] []) : (memref<8xi32>)
  return
}

// -----

// Test: gpu_symmetric_heap put outside an air.rank scope is rejected.
air.channel @sym_chan_put [] {channel_type = "gpu_symmetric_heap"}
func.func @sym_put_no_rank(%m: memref<128xf32>) {
  // expected-error @+1 {{'air.channel.put' op channel_type="gpu_symmetric_heap" put requires an enclosing air.rank scope}}
  air.channel.put @sym_chan_put[] (%m[] [] []) : (memref<128xf32>)
  return
}

// -----

// Test: gpu_symmetric_heap get outside an air.rank scope is rejected.
air.channel @sym_chan_get [] {channel_type = "gpu_symmetric_heap"}
func.func @sym_get_no_rank(%m: memref<128xf32>) {
  // expected-error @+1 {{'air.channel.get' op channel_type="gpu_symmetric_heap" get requires an enclosing air.rank scope}}
  air.channel.get @sym_chan_get[] (%m[] [] []) : (memref<128xf32>)
  return
}

// -----

// Test: air.refeed_count of zero is rejected (must be >= 1).
// expected-error @+1 {{'air.channel' op "air.refeed_count" (0) must be in [1, INT32_MAX]}}
air.channel @refeed_zero [1, 1] {air.refeed_count = 0 : i32}

// -----

// Test: negative air.refeed_count is rejected.
// expected-error @+1 {{'air.channel' op "air.refeed_count" (-2) must be in [1, INT32_MAX]}}
air.channel @refeed_neg [1, 1] {air.refeed_count = -2 : i32}

// -----

// Test: air.refeed_count that overflows the 32-bit lock range is rejected.
// expected-error @+1 {{'air.channel' op "air.refeed_count" (4294967296) must be in [1, INT32_MAX]}}
air.channel @refeed_huge [1, 1] {air.refeed_count = 4294967296 : i64}

// -----

// Test: non-integer air.refeed_count is rejected.
// expected-error @+1 {{'air.channel' op "air.refeed_count" must be an integer attribute}}
air.channel @refeed_str [1, 1] {air.refeed_count = "4"}

// -----

// Test: valid air.refeed_count (positive test - should pass).
air.channel @refeed_ok [1, 1] {air.refeed_count = 4 : i32}

// -----

// A per-emission air.refeed_count override on a put is an authoritative carrier
// (getRefeedCount honors it), so it is validated the same as the channel-level
// count: zero is rejected.
air.channel @refeed_op_zero [1, 1]
func.func @channel_put_refeed_zero(%m: memref<64xi32>) {
  // expected-error @+1 {{'air.channel.put' op "air.refeed_count" (0) must be in [1, INT32_MAX]}}
  air.channel.put @refeed_op_zero[] (%m[] [] []) {air.refeed_count = 0 : i32} : (memref<64xi32>)
  return
}

// -----

// Per-emission override on a put that overflows the 32-bit lock range is
// rejected (would silently deadlock the DMA self-loop otherwise).
air.channel @refeed_op_huge [1, 1]
func.func @channel_put_refeed_huge(%m: memref<64xi32>) {
  // expected-error @+1 {{'air.channel.put' op "air.refeed_count" (4294967296) must be in [1, INT32_MAX]}}
  air.channel.put @refeed_op_huge[] (%m[] [] []) {air.refeed_count = 4294967296 : i64} : (memref<64xi32>)
  return
}

// -----

// Non-integer per-emission override on a put is rejected (getRefeedCount would
// otherwise fall through and silently ignore the override).
air.channel @refeed_op_str [1, 1]
func.func @channel_put_refeed_str(%m: memref<64xi32>) {
  // expected-error @+1 {{'air.channel.put' op "air.refeed_count" must be an integer attribute}}
  air.channel.put @refeed_op_str[] (%m[] [] []) {air.refeed_count = "4"} : (memref<64xi32>)
  return
}

// -----

// Per-emission override on a get is validated too: negative is rejected.
air.channel @refeed_op_get_neg [1, 1]
func.func @channel_get_refeed_neg(%m: memref<64xi32>) {
  // expected-error @+1 {{'air.channel.get' op "air.refeed_count" (-2) must be in [1, INT32_MAX]}}
  air.channel.get @refeed_op_get_neg[] (%m[] [] []) {air.refeed_count = -2 : i32} : (memref<64xi32>)
  return
}

// -----

// Valid per-emission override of 1 (disables a channel's re-feed default on
// this emission - positive test, should pass).
air.channel @refeed_op_ok [1, 1] {air.refeed_count = 4 : i32}
func.func @channel_put_refeed_ovr_ok(%m: memref<64xi32>) {
  air.channel.put @refeed_op_ok[] (%m[] [] []) {air.refeed_count = 1 : i32} : (memref<64xi32>)
  return
}

// -----

// Test: packet_ids on a non-packet channel is rejected.
// expected-error @+1 {{'air.channel' op "packet_ids" is only valid on a "npu_dma_packet" channel}}
air.channel @pids_wrong_type [] {channel_type = "npu_dma_stream", packet_ids = [1, 2]}

// -----

// Test: packet_ids out of the 5-bit pkt_id range is rejected.
// expected-error @+1 {{'air.channel' op "packet_ids" id (40) must be in [0, 31]}}
air.channel @pids_range [] {channel_type = "npu_dma_packet", packet_ids = [40]}

// -----

// Test: negative packet_ids id is rejected.
// expected-error @+1 {{'air.channel' op "packet_ids" id (-1) must be in [0, 31]}}
air.channel @pids_neg [] {channel_type = "npu_dma_packet", packet_ids = [-1]}

// -----

// Test: duplicate packet_ids are rejected.
// expected-error @+1 {{'air.channel' op "packet_ids" id (3) is duplicated}}
air.channel @pids_dup [] {channel_type = "npu_dma_packet", packet_ids = [3, 3]}

// -----

// Test: non-integer packet_ids element is rejected.
// expected-error @+1 {{'air.channel' op "packet_ids" elements must be integer attributes}}
air.channel @pids_str [] {channel_type = "npu_dma_packet", packet_ids = ["x"]}

// -----

// Test: valid packet_ids (positive test - should pass).
air.channel @pids_ok [] {channel_type = "npu_dma_packet", packet_ids = [1, 4]}

// -----

// A put or get names one channel of its bundle: one index per dimension.
air.channel @rank2 [2, 2]
func.func @index_count(%m : memref<8xi32>) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{'air.channel.put' op has 1 channel indices, but @rank2 has rank 2}}
  air.channel.put @rank2[%c0] (%m[] [] []) : (memref<8xi32>)
  return
}

// -----

air.channel @four [2, 2]
func.func @no_index_on_bundle(%m : memref<8xi32>) {
  // expected-error @+1 {{'air.channel.get' op has no channel indices, but @four is a bundle of more than one channel}}
  air.channel.get @four[] (%m[] [] []) : (memref<8xi32>)
  return
}

// -----

air.channel @two [2]
func.func @index_out_of_range(%m : memref<8xi32>) {
  %c2 = arith.constant 2 : index
  // expected-error @+1 {{'air.channel.put' op channel index 0 (2) is outside @two's dimension of size 2}}
  air.channel.put @two[%c2] (%m[] [] []) : (memref<8xi32>)
  return
}

// -----

// A get on a broadcast channel addresses the broadcast shape; a put the
// bundle.
air.channel @bc [1, 1] {broadcast_shape = [1, 4]}
func.func @broadcast_get_range(%m : memref<8xi32>) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  air.channel.put @bc[%c0, %c0] (%m[] [] []) : (memref<8xi32>)
  air.channel.get @bc[%c0, %c3] (%m[] [] []) : (memref<8xi32>)
  // expected-error @+1 {{'air.channel.get' op channel index 1 (4) is outside @bc's dimension of size 4}}
  air.channel.get @bc[%c0, %c4] (%m[] [] []) : (memref<8xi32>)
  return
}

// -----

air.channel @bc2 [1, 1] {broadcast_shape = [1, 4]}
func.func @broadcast_get_needs_index(%m : memref<8xi32>) {
  air.channel.put @bc2[] (%m[] [] []) : (memref<8xi32>)
  // expected-error @+1 {{'air.channel.get' op has no channel indices, but @bc2 is a bundle of more than one channel}}
  air.channel.get @bc2[] (%m[] [] []) : (memref<8xi32>)
  return
}
