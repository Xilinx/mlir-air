//===- aievec_input.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// aircc parses input that already holds aievec ops, as a front end may emit
// them into a herd.

// REQUIRES: aie
// RUN: rm -rf %t && mkdir -p %t && cd %t && aircc -v %s --device=npu2 --tmpdir=%t --output-format=none 2>&1 | FileCheck %s
// CHECK-NOT: not found for custom op
// CHECK: Running pipeline:

module {
  func.func @lut(%x: vector<16xbf16>, %ab: memref<256xf32, 2 : i32>, %cd: memref<256xf32, 2 : i32>) -> vector<16xf32> {
    %y = aievec.linear_approx %x, %ab, %cd {bias = 32 : i32, step_bits = -3 : i32} : vector<16xbf16>, memref<256xf32, 2 : i32>, memref<256xf32, 2 : i32> -> vector<16xf32>
    return %y : vector<16xf32>
  }
}
