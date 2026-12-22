//===- herd_free_lock.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-to-aie="emit-while-loop=false row-offset=2 col-offset=0 device=npu2" -split-input-file %s | FileCheck %s

// A core that reruns its herd reads a new arm every run, so it tells the
// runtime sequence when it has read one: it releases its free lock right after
// loading its operands. The lock starts released.

// CHECK-LABEL: aie.device(npu2) @rep
// CHECK-DAG: %[[HERD:.*]] = aie.lock(%{{.*}}, 0) {init = 0 : i32, sym_name = "__air_herd_lock_0_2"}
// CHECK-DAG: %[[FREE:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 1 : i32, sym_name = "__air_herd_free_0_2"}
// CHECK-DAG: %[[RTP:.*]] = aie.buffer(%{{.*}}) {sym_name = "__air_herd_rtp_0_2"}
// CHECK: aie.core
// CHECK: aie.use_lock(%[[HERD]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: %{{.*}} = memref.load %[[RTP]]
// CHECK-NEXT: aie.use_lock(%[[FREE]], Release, %{{.*}})
// CHECK: air.reruns
func.func @in_loop(%arg0: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %i = %c0 to %c2 step %c1 {
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%v=%arg0) : i32 {
      air.segment @rep args(%sv=%v) : i32 {
        %c1_s = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) args(%a=%sv) : i32 {
          %z = arith.constant 0 : index
          %m = memref.alloc() : memref<16xi32, 2>
          memref.store %a, %m[%z] : memref<16xi32, 2>
          memref.dealloc %m : memref<16xi32, 2>
        }
      }
    }
  }
  return
}

// -----

// A core that runs once reads its one arm: no free lock.

// CHECK-LABEL: aie.device(npu2) @once
// CHECK: sym_name = "__air_herd_lock_0_2"
// CHECK-NOT: __air_herd_free
// CHECK: aie.core
// CHECK-NOT: Release
// CHECK: aie.end
func.func @single(%arg0: i32) {
  %c1 = arith.constant 1 : index
  air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%v=%arg0) : i32 {
    air.segment @once args(%sv=%v) : i32 {
      %c1_s = arith.constant 1 : index
      air.herd @h tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) args(%a=%sv) : i32 {
        %z = arith.constant 0 : index
        %m = memref.alloc() : memref<16xi32, 2>
        memref.store %a, %m[%z] : memref<16xi32, 2>
        memref.dealloc %m : memref<16xi32, 2>
      }
    }
  }
  return
}
