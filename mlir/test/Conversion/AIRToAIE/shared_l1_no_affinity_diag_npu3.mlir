//===- shared_l1_no_affinity_diag_npu3.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// On this target compute tiles cannot reach a neighbour's data memory, so no
// tile can host a buffer two cores hand data through. Core 0 writes, core 1
// reads: an error, with a note saying why the target cannot share L1 at all.

// RUN: not air-opt %s -air-to-aie='device=npu3 row-offset=2' 2>&1 | FileCheck %s

// CHECK: error: {{.*}}L1 buffer is shared by 2 cores, but no tile has legal memory affinity with all of them
// CHECK-SAME: route it through a channel
// CHECK-SAME: compute tiles on this target have no load/store interface
// CHECK: note: cores at:
module {
  func.func @single_herd_shared_l1() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        // Shared L1 buffer allocated at segment level, passed to the single herd.
        %shared = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        air.herd @col tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%sbuf=%shared) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          scf.index_switch %ty
          case 0 {
            %cst = arith.constant 1.0 : bf16
            %v = vector.broadcast %cst : bf16 to vector<16xbf16>
            vector.transfer_write %v, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
            scf.yield
          }
          default {
            %cst0 = arith.constant 0.0 : bf16
            %v = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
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
