//===- aie4_vectorization_missing.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// With an aiecc without the AIE4 Vector->AIEVec lowering, aircc leaves it
// off on npu3 and refuses a request for it.

// UNSUPPORTED: aie4_vectorization
// RUN: rm -rf %t && mkdir -p %t
// RUN: aircc %s --device=npu3 --tmpdir=%t/off --output-format=none -v > %t/off.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/off.log --check-prefix=OFF
// RUN: not aircc %s --device=npu3 --tmpdir=%t/on --output-format=none --enable-aie4-vectorization 2>&1 | FileCheck %s --check-prefix=ON

// OFF: aiecc
// OFF-NOT: enable-aie4-vectorization

// ON: Error: --enable-aie4-vectorization needs an aiecc with the AIE4 Vector->AIEVec lowering, and {{.*}}aiecc{{.*}} does not have it.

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
