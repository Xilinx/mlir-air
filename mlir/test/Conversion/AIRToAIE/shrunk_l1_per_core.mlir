//===- shrunk_l1_per_core.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// An L1 buffer allocated outside a 1x4 herd, marked air.shrinkage: it is
// already a copy per core, whatever its cores do with it. No tile has memory
// affinity with all four cores, and none is needed.
// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @shrunk_buffer
module {
  func.func private @accumulate(memref<64xbf16, 2>) attributes {link_with = "acc.o", llvm.emit_c_interface}
  func.func @shrunk_buffer() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %acc = memref.alloc() {air.shrinkage = true} : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          func.call @accumulate(%a) : (memref<64xbf16, 2>) -> ()
          air.herd_terminator
        }
        memref.dealloc %acc : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
