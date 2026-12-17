//===- herd_body_lowered_once.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="device=npu2 row-offset=2 col-offset=0 test-patterns=to-aie-mlir,after-lower-execute" | FileCheck %s

// The herd body's air.execute ops and async tokens are lowered once, before
// the body is cloned into the cores; each core still gets its own tile index,
// so the offset computed from it differs between them.
// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.core(%{{.*}}tile_1_2)
// CHECK-NOT: air.execute
// CHECK-NOT: !air.async.token
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@chan[%c1{{.*}}, %c0{{.*}}] (%{{.*}}[%c16{{.*}}] [%c16{{.*}}] [%c1{{.*}}])
// CHECK: aie.core(%{{.*}}tile_0_2)
// CHECK-NOT: air.execute
// CHECK-NOT: !air.async.token
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@chan[%c0{{.*}}, %c0{{.*}}] (%{{.*}}[%c0{{.*}}] [%c16{{.*}}] [%c1{{.*}}])
// CHECK: aie.end

air.channel @chan [2, 1]
func.func @f() {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %l = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) {
    %s = air.segment @seg async {
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %h = air.herd @herd async tile (%tx, %ty) in (%sx=%c2_0, %sy=%c1_0) {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c16 = arith.constant 16 : index
        %t0, %buf = air.execute -> (memref<32xi32, 2>) {
          %a = memref.alloc() : memref<32xi32, 2>
          air.execute_terminator %a : memref<32xi32, 2>
        }
        %t1, %off = air.execute -> (index) {
          %o = arith.muli %tx, %c16 : index
          air.execute_terminator %o : index
        }
        %r = scf.for %i = %c0 to %c4 step %c1_1 iter_args(%t = %t0) -> (!air.async.token) {
          %g = air.channel.get async [%t, %t1] @chan[%tx, %ty] (%buf[%off] [%c16] [%c1_1]) : (memref<32xi32, 2>)
          scf.yield %g : !air.async.token
        }
        %t2 = air.execute [%r] {
          memref.dealloc %buf : memref<32xi32, 2>
        }
      }
    }
  }
  return
}
