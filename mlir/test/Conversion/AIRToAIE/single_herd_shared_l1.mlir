//===- single_herd_shared_l1.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Tests intra-herd (core-to-core) shared L1 buffer lowering in AIRToAIE.
// A SINGLE air.herd contains multiple cores that hand data to each other
// through a segment-scope L1 buffer passed as a herd operand. Per-core role
// (writer vs reader) is selected from the tile index via scf.index_switch.
// The cores hand the buffer over with counting tokens (air.token): the writer
// takes "empty" and gives "full", the reader the reverse.

// RUN: air-opt %s -air-to-aie='device=npu1 row-offset=2' --split-input-file | FileCheck %s

// A [1,2] herd: core ty=0 writes the shared buffer, core ty=1 reads it.
// Expected:
// - A single shared aie.buffer (on the reader tile), NOT a per-core local copy.
// - The tokens become locks on that tile: "empty" init=1, "full" init=0.
// - Writer core: acquire(empty) -> write -> release(full).
// - Reader core: acquire(full) -> release(empty) (its unused read folds away).
// - No aie.flow between the two compute tiles (data moves via shared L1, not DMA).

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[WRITER:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[READER:.*]] = aie.tile(0, 3)
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%[[READER]], {{.*}}) {init = 0 : i32, sym_name = "shared_l1{{.*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%[[READER]], {{.*}}) {init = 1 : i32, sym_name = "shared_l1{{.*}}_token{{[0-9]+}}"}
// CHECK-DAG: %[[SHARED_BUF:.*]] = aie.buffer(%[[READER]]) {sym_name = "shared_l1{{.*}}"} : memref<64xbf16, 2>

// CHECK-NOT: aie.flow

// Reader core (tile_0_3) is emitted first.
// CHECK: aie.core(%[[READER]])
// CHECK: %[[C1_R:.*]] = arith.constant 1 : i32
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %[[C1_R]])
// CHECK: aie.use_lock(%[[EMPTY]], Release, %[[C1_R]])

// Writer core (tile_0_2) is emitted second.
// CHECK: aie.core(%[[WRITER]])
// CHECK: %[[C1_W:.*]] = arith.constant 1 : i32
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %[[C1_W]])
// CHECK: vector.transfer_write {{.*}}, %[[SHARED_BUF]]
// CHECK: aie.use_lock(%[[FULL]], Release, %[[C1_W]])

module {
  func.func @single_herd_shared_l1() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        // Shared L1 buffer allocated at segment level, passed to the single herd.
        %shared = memref.alloc() : memref<64xbf16, 2>
        %full = air.token.alloc %shared : memref<64xbf16, 2>
        %empty = air.token.alloc %shared init(1) : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        air.herd @col tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%sbuf=%shared, %f=%full, %e=%empty) : memref<64xbf16, 2>, !air.token, !air.token attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          scf.index_switch %ty
          case 0 {
            %cst = arith.constant 1.0 : bf16
            %v = vector.broadcast %cst : bf16 to vector<16xbf16>
            air.token.acquire %e
            vector.transfer_write %v, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
            air.token.release %f
            scf.yield
          }
          default {
            %cst0 = arith.constant 0.0 : bf16
            air.token.acquire %f
            %v = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
            air.token.release %e
            scf.yield
          }
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
