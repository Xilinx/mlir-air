//===- aie4_vectorization.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// aircc runs mlir-aie's AIE4 vectorization on npu3 unless told not to, where
// mlir-aie has it (aie4_vectorization_default.mlir), and refuses the flag for
// other devices only when it is asked for.

// RUN: rm -rf %t && mkdir -p %t
// RUN: aircc %s --device=npu3 --tmpdir=%t/off --output-format=none -v --enable-aie4-vectorization=false > %t/off.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/off.log --check-prefix=OFF
// RUN: not aircc %s --device=npu2 --tmpdir=%t/npu2on --output-format=none --enable-aie4-vectorization 2>&1 | FileCheck %s --check-prefix=NPU2ON
// RUN: aircc %s --device=npu2 --tmpdir=%t/npu2off --output-format=none -v --enable-aie4-vectorization=false > %t/npu2off.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/npu2off.log --check-prefix=NPU2OFF

// OFF: aiecc
// OFF-NOT: enable-aie4-vectorization

// NPU2ON: Error: --enable-aie4-vectorization applies to AIE4 targets only, but --device=npu2.

// NPU2OFF: aiecc
// NPU2OFF-NOT: enable-aie4-vectorization

module {
  func.func @copy(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.herd @herd_0 tile (%x, %y) in (%sx = %c1, %sy = %c1) args(%a = %arg0, %b = %arg1) : memref<64xi32>, memref<64xi32> {
      %buf = memref.alloc() : memref<64xi32, 2 : i32>
      air.dma_memcpy_nd (%buf[] [] [], %a[] [] []) : (memref<64xi32, 2 : i32>, memref<64xi32>)
      air.dma_memcpy_nd (%b[] [] [], %buf[] [] []) : (memref<64xi32>, memref<64xi32, 2 : i32>)
      memref.dealloc %buf : memref<64xi32, 2 : i32>
    }
    return
  }
}
