//===- single_herd_no_share_self_contained.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// A herd-operand L1 buffer that every core of a [1,2] herd writes whole
// (vector.transfer_write) and then streams out (air.channel.put). Each core
// meant its own copy, but a buffer allocated outside the herd is one buffer the
// cores share, and both tiles' DMAs would read it: an error. Per-core buffers
// are allocated in the herd body.

// RUN: not air-opt %s -air-to-aie='device=npu2 row-offset=2 test-patterns=to-aie-mlir' 2>&1 | FileCheck %s
// CHECK: error: {{.*}}L1 buffer is shared by the cores of one herd and accessed by the DMAs of 2 tiles

// No shared buffer / shared locks: the operand is cloned per core instead.

module {
  air.channel @out_chan [2]
  func.func @self_contained(%arg0: memref<128xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) args(%host=%arg0) : memref<128xbf16> {
      %c0 = arith.constant 0 : index
      %c1_g = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      air.channel.get @out_chan[%c0] (%host[] [%c8] [%c1_g]) : (memref<128xbf16>)
      air.channel.get @out_chan[%c1_g] (%host[] [%c8] [%c1_g]) : (memref<128xbf16>)
      air.segment @seg {
        %shared = memref.alloc() : memref<8xbf16, 2 : i32>
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        air.herd @col tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%buf=%shared) : memref<8xbf16, 2 : i32> attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_b = arith.constant 0 : index
          %cst = arith.constant 1.0 : bf16
          // Every core writes its own copy, then streams that copy out. Each
          // core is self-contained: writer set == reader set -> not shared.
          %v = vector.broadcast %cst : bf16 to vector<8xbf16>
          vector.transfer_write %v, %buf[%c0_b] {in_bounds = [true]} : vector<8xbf16>, memref<8xbf16, 2 : i32>
          air.channel.put @out_chan[%ty] (%buf[] [] []) : (memref<8xbf16, 2 : i32>)
        }
      }
    }
    return
  }
}
