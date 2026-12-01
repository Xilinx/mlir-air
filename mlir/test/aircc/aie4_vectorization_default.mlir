//===- aie4_vectorization_default.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// With an mlir-aie that has the AIE4 Vector->AIEVec lowering, aircc runs it on
// npu3 by default.

// REQUIRES: aie4_vectorization
// RUN: rm -rf %t && mkdir -p %t
// RUN: aircc %s --device=npu3 --tmpdir=%t/on --output-format=none -v > %t/on.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/on.log --check-prefix=ON

// ON: aiecc {{.*}}--enable-aie4-vectorization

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
