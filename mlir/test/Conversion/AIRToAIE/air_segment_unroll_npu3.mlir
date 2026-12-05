//===- air_segment_unroll_npu3.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie='row-offset=2 col-offset=0 device=npu3 test-patterns=to-aie-mlir' | FileCheck %s --check-prefix=NPU3
// RUN: air-opt %s -split-input-file -air-to-aie='row-offset=2 col-offset=0 device=npu3_2col test-patterns=to-aie-mlir' | FileCheck %s --check-prefix=COL2

// Segment unrolling on the npu3 family gives each copy a column sub-device.
// A factor that does not divide the columns leaves the remaining column
// unused, and a copy that would get no column keeps the original device.

// Three copies of npu3, and three of npu3_2col, which has too few columns.
// NPU3: aie.device(npu3_1col) @seg_0_0
// NPU3: aie.device(npu3_1col) @seg_1_0
// NPU3: aie.device(npu3_1col) @seg_2_0
// COL2: aie.device(npu3_2col) @seg_0_0
// COL2: aie.device(npu3_2col) @seg_1_0
// COL2: aie.device(npu3_2col) @seg_2_0
module {
  func.func @f(%arg0: memref<64xi32>) {
    %0 = air.launch async () in () attributes {id = 1 : i32} {
      %c1 = arith.constant 1 : index
      %cf = arith.constant 3 : index
      %s = air.segment @seg async unroll(%ux, %uy) in (%sx=%cf, %sy=%c1) attributes {id = 2 : i32} {
        %c1s = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%a=%c1s, %b=%c1s) attributes {id = 3 : i32} {
          %t, %buf = air.execute -> (memref<32xi32, 2>) {
            %alloc = memref.alloc() : memref<32xi32, 2>
            air.execute_terminator %alloc : memref<32xi32, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// Two copies: one column each on npu3 (the third column unused) and on
// npu3_2col.
// NPU3: // -----
// COL2: // -----
// NPU3: aie.device(npu3_1col) @seg_0_0
// NPU3: aie.device(npu3_1col) @seg_1_0
// NPU3-NOT: @seg_2_0
// COL2: aie.device(npu3_1col) @seg_0_0
// COL2: aie.device(npu3_1col) @seg_1_0
// COL2-NOT: @seg_2_0
module {
  func.func @f(%arg0: memref<64xi32>) {
    %0 = air.launch async () in () attributes {id = 1 : i32} {
      %c1 = arith.constant 1 : index
      %cf = arith.constant 2 : index
      %s = air.segment @seg async unroll(%ux, %uy) in (%sx=%cf, %sy=%c1) attributes {id = 2 : i32} {
        %c1s = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%a=%c1s, %b=%c1s) attributes {id = 3 : i32} {
          %t, %buf = air.execute -> (memref<32xi32, 2>) {
            %alloc = memref.alloc() : memref<32xi32, 2>
            air.execute_terminator %alloc : memref<32xi32, 2>
          }
        }
      }
    }
    return
  }
}
