//===- herd_rtp_scratchpad_constant_source.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: not air-opt -airrt-to-npu %s 2>&1 | FileCheck %s

// Two funcs load one herd whose slot reads a scratchpad parameter, which the
// host writes from a sequence argument. The second func passes the slot a
// constant: there is no argument to write the parameter from.

// CHECK: error: {{.*}}slot 0 is read from scratchpad parameter __air_param_argrtp_1, but this sequence passes it a value not computed from one of its arguments
module {
  aiex.scratchpad_parameter @__air_param_argrtp_1 : i32
  aie.device(npu2) @seg {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %__air_herd_lock_0_2 = aie.lock(%tile_0_2, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
    %__air_herd_rtp_0_2 = aie.buffer(%tile_0_2) {sym_name = "__air_herd_rtp_0_2"} : memref<1xi32>
    %core_0_2 = aie.core(%tile_0_2) {
      aie.end
    } {air.herd_name = "herd_0", link_with = "kernel.o"}
  } {sym_name = "seg"}

  airrt.module_metadata {
    airrt.segment_metadata attributes {sym_name = "seg"} {
      airrt.herd_metadata {size_x = 1 : i64, size_y = 1 : i64, loc_x = 0 : i64, loc_y = 2 : i64, sym_name = "herd_0"}
    }
  }

  func.func @first(%arg0: memref<64xi32>, %L: i32, %M: i32) {
    %h0 = airrt.herd_load "herd_0" (%L) {segment_name = "seg", air.herd_params = ["__air_param_argrtp_1"]} : (i32) -> i64
    %p = airrt.segment_load "seg" : i64
    return
  }
  func.func @second(%arg0: memref<64xi32>, %L: i32, %M: i32) {
    %c8 = arith.constant 8 : i32
    %h0 = airrt.herd_load "herd_0" (%c8) {segment_name = "seg", air.herd_params = ["__air_param_argrtp_1"]} : (i32) -> i64
    %p = airrt.segment_load "seg" : i64
    return
  }
}
