//===- air_shim_runtime_size_unit_dims.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-std | FileCheck %s

// A shim transfer of more than four dimensions, one of them a run-time size:
// its extent-1 dimensions address nothing but their offset (here a run-time
// job index and two static ones), which moves into the innermost dimension's
// offset, so the four that remain fit a shim BD.

// CHECK-LABEL: func.func @unit_dims
// CHECK: %[[J:.*]] = arith.index_cast %arg1 : i32 to index
// CHECK: %[[JS:.*]] = arith.muli %[[J]], %c49152{{.*}} : index
// CHECK: %[[O:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK: airrt.dma_memcpy_nd(%{{.*}}, %{{.*}}, %{{.*}}, %arg0[0, 0, 0, %[[O]]], [3, %{{.*}}, 4, 64], [4096, 256, 12288, 1]) {chan_name = @cu, metadata = @drainU}
module {
  aie.device(npu2) {
    %t = aie.tile(0, 0)
    aie.shim_dma_allocation @drainU(%t, S2MM, 0)
  } {sym_name = "segu"}
  air.channel @cu [1, 1]
  func.func @unit_dims(%out: memref<4x4x3x2x2x4x64xbf16>, %job: i32, %n: i32) {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%i, %j) in (%si=%c1, %sj=%c1) args(%aout=%out, %aj=%job, %an=%n) : memref<4x4x3x2x2x4x64xbf16>, i32, i32 {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %c1024 = arith.constant 1024 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      %c4096 = arith.constant 4096 : index
      %c12288 = arith.constant 12288 : index
      %c49152 = arith.constant 49152 : index
      %ji = arith.index_cast %aj : i32 to index
      %ni = arith.index_cast %an : i32 to index
      // [job][round][mg][row][group][piece][half slot], transposed reads
      %d = air.channel.get async  @cu[] (%aout[%ji, %c0, %c0, %c0, %c1_1, %c2, %c0] [%c1_1, %c3, %ni, %c4, %c1_1, %c1_1, %c64] [%c49152, %c4096, %c256, %c12288, %c512, %c64, %c1_1]) {id = 1 : i32, metadata = @drainU} : (memref<4x4x3x2x2x4x64xbf16>)
      %e = air.wait_all async [%d] {air.launch_end}
      %s = air.segment @segu async {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @hu async  tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %tok, %a = air.execute -> (memref<64xbf16, 2>) {
            %alloc = memref.alloc() : memref<64xbf16, 2>
            air.execute_terminator %alloc : memref<64xbf16, 2>
          }
          %pk = air.channel.put async [%tok]  @cu[] (%a[] [] []) {id = 2 : i32} : (memref<64xbf16, 2>)
        }
      }
      air.launch_terminator
    }
    return
  }
}
