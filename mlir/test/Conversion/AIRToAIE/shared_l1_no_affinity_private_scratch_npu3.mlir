//===- shared_l1_no_affinity_private_scratch_npu3.mlir ---------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Two herds name one L1 alloc on AIE4, where no tile can host it. Every core
// writes the buffer before reading it, but it is still one buffer the cores
// share: an error, as on other targets, with the note that this target has no
// shared L1 between cores. Scratch each core uses alone is allocated in the
// herd body.

// RUN: not air-opt %s -air-to-aie='device=npu3 row-offset=2' 2>&1 | FileCheck %s

// CHECK: error: {{.*}}L1 buffer is shared by 2 cores, but no tile has legal memory affinity with all of them
// CHECK-SAME: If each core needs its own copy, allocate it inside the herd body
// CHECK-SAME: compute tiles on this target have no load/store interface
module {
  func.func @private_scratch_two_herds() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        // One L1 alloc, named by two herds, used by each core as scratch.
        %scratch = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        air.herd @phase0 tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%sbuf=%scratch) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %cst = arith.constant 1.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
          %r = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
          vector.transfer_write %r, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
          air.herd_terminator
        }
        air.herd @phase1 tile (%tx, %ty) in (%hx=%c1_0, %hy=%c2_0) args(%sbuf=%scratch) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %cst = arith.constant 2.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          %v = vector.broadcast %cst : bf16 to vector<16xbf16>
          vector.transfer_write %v, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
          %r = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
          vector.transfer_write %r, %sbuf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<64xbf16, 2>
          air.herd_terminator
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
