//===- aie4_vectorization_probe.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// aircc asks the aiecc it runs, through its --help, whether it has the AIE4
// Vector->AIEVec lowering. The aiecc here is a script standing in for one with
// the lowering and one without, so this runs whatever mlir-aie is installed.

// UNSUPPORTED: system-windows
// RUN: rm -rf %t && mkdir -p %t

// With the lowering, npu3 gets it by default and on request, and not when it
// is turned off.
// RUN: env PATH=%S/Inputs/aiecc-with-aie4-vectorization:%PATH% aircc %s --device=npu3 --tmpdir=%t/a --output-format=none -v | FileCheck %s --check-prefix=ON
// RUN: env PATH=%S/Inputs/aiecc-with-aie4-vectorization:%PATH% aircc %s --device=npu3 --tmpdir=%t/b --output-format=none -v --enable-aie4-vectorization | FileCheck %s --check-prefix=ON
// RUN: env PATH=%S/Inputs/aiecc-with-aie4-vectorization:%PATH% aircc %s --device=npu3 --tmpdir=%t/c --output-format=none -v --enable-aie4-vectorization=false | FileCheck %s --check-prefix=OFF

// Without it, the default stays off and a request for it is an error.
// RUN: env PATH=%S/Inputs/aiecc-without-aie4-vectorization:%PATH% aircc %s --device=npu3 --tmpdir=%t/d --output-format=none -v | FileCheck %s --check-prefix=OFF
// RUN: not env PATH=%S/Inputs/aiecc-without-aie4-vectorization:%PATH% aircc %s --device=npu3 --tmpdir=%t/e --output-format=none --enable-aie4-vectorization 2>&1 | FileCheck %s --check-prefix=MISSING

// Other devices never get it, even from an aiecc that has it.
// RUN: env PATH=%S/Inputs/aiecc-with-aie4-vectorization:%PATH% aircc %s --device=npu2 --tmpdir=%t/f --output-format=none -v | FileCheck %s --check-prefix=OFF
// RUN: not env PATH=%S/Inputs/aiecc-with-aie4-vectorization:%PATH% aircc %s --device=npu2 --tmpdir=%t/g --output-format=none --enable-aie4-vectorization 2>&1 | FileCheck %s --check-prefix=NPU2

// ON: Running aiecc with options: {{.*}}--enable-aie4-vectorization

// OFF: Running aiecc with options:
// OFF-NOT: enable-aie4-vectorization

// MISSING: Error: --enable-aie4-vectorization needs an aiecc with the AIE4 Vector->AIEVec lowering, and {{.*}}aiecc-without-aie4-vectorization{{/|\\}}aiecc does not have it.

// NPU2: Error: --enable-aie4-vectorization applies to AIE4 targets only, but --device=npu2.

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
