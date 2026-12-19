//===- herd_parallel_channel_unroll.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 test-patterns=to-aie-mlir,after-clone-memcpys" | FileCheck %s
// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 test-patterns=to-aie-mlir" | FileCheck %s --check-prefix=OUTLINE

// The scf.parallel around the put runs to the herd's width, which is a
// constant only once the herd is outlined into cores: each core unrolls it
// into one put per channel index.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-NOT: air.core_body_lowered
// CHECK: aie.core(%{{.*}}) {
// CHECK-NOT: scf.parallel
// CHECK: air.channel.put @c[%{{.*}}, %{{.*}}]
// CHECK: air.channel.put @c[%{{.*}}, %{{.*}}]
// CHECK: aie.core(%{{.*}}) {
// CHECK-NOT: scf.parallel
// CHECK: air.channel.put @c[%{{.*}}, %{{.*}}]
// CHECK: air.channel.put @c[%{{.*}}, %{{.*}}]

// OUTLINE-NOT: air.core_body_lowered

air.channel @c [2, 1]
func.func @herd_width_loop() {
  %c1 = arith.constant 1 : index
  air.launch (%a) in (%n=%c1) {
    air.segment @seg {
      %c2 = arith.constant 2 : index
      %c1s = arith.constant 1 : index
      air.herd @h tile (%tx, %ty) in (%sx=%c2, %sy=%c1s) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0 = arith.constant 0 : index
        %c1h = arith.constant 1 : index
        %buf = memref.alloc() : memref<8xi32, 2>
        scf.parallel (%i) = (%c0) to (%sx) step (%c1h) {
          air.channel.put @c[%i, %c0] (%buf[] [] []) : (memref<8xi32, 2>)
          scf.reduce
        }
        memref.dealloc %buf : memref<8xi32, 2>
      }
    }
  }
  return
}
