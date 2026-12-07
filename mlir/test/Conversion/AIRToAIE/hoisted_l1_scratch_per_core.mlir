//===- hoisted_l1_scratch_per_core.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// L1 buffers allocated outside a 1x4 herd that each core can own. No tile has
// memory affinity with all four cores, and none is needed: each buffer lowers
// to a copy per core.
// RUN: air-opt %s -split-input-file -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// Scratch hoisted out of the herd: every core fills the whole buffer before
// reading it, so each core reads only what it wrote itself.
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @hoisted_scratch
module {
  func.func private @sink(memref<16xbf16, 2>) attributes {link_with = "sink.o", llvm.emit_c_interface}
  func.func @hoisted_scratch() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %scratch = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%sbuf=%scratch) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %cst = arith.constant 2.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          linalg.fill ins(%cst : bf16) outs(%sbuf : memref<64xbf16, 2>)
          %v = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
          %priv = memref.alloc() : memref<16xbf16, 2>
          vector.transfer_write %v, %priv[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, 2>
          func.call @sink(%priv) : (memref<16xbf16, 2>) -> ()
          memref.dealloc %priv : memref<16xbf16, 2>
          air.herd_terminator
        }
        memref.dealloc %scratch : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The fill sits under a guard that holds on every core of the herd.
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<64xbf16, 2>
// CHECK: func.func @scratch_filled_under_guard
#all_rows = affine_set<()[s0] : (s0 >= 0, -s0 + 3 >= 0)>
module {
  func.func private @sink(memref<16xbf16, 2>) attributes {link_with = "sink.o", llvm.emit_c_interface}
  func.func @scratch_filled_under_guard() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %scratch = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%sbuf=%scratch) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %cst = arith.constant 2.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          affine.if #all_rows()[%ty] {
            linalg.fill ins(%cst : bf16) outs(%sbuf : memref<64xbf16, 2>)
          }
          %v = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
          %priv = memref.alloc() : memref<16xbf16, 2>
          vector.transfer_write %v, %priv[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, 2>
          func.call @sink(%priv) : (memref<16xbf16, 2>) -> ()
          memref.dealloc %priv : memref<16xbf16, 2>
          air.herd_terminator
        }
        memref.dealloc %scratch : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// A buffer marked air.shrinkage is already a copy per core, whatever its
// cores do with it.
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

// -----

// Two scratch buffers, each read at an index an inner loop carries: a's
// starts where the outer loop's induction variable sets it, b's steps by it.
// The elements read depend on the outer loop through the carried index.
// CHECK-DAG: aie.buffer(%tile_0_2) {{.*}}: memref<64xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_2) {{.*}}: memref<32xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_3) {{.*}}: memref<64xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_3) {{.*}}: memref<32xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_4) {{.*}}: memref<64xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_4) {{.*}}: memref<32xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_5) {{.*}}: memref<64xbf16, 2>
// CHECK-DAG: aie.buffer(%tile_0_5) {{.*}}: memref<32xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<{{64|32}}xbf16, 2>
// CHECK: func.func @scratch_read_at_carried_index
module {
  func.func private @sink(memref<16xbf16, 2>) attributes {link_with = "sink.o", llvm.emit_c_interface}
  func.func @scratch_read_at_carried_index() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %sa = memref.alloc() : memref<64xbf16, 2>
        %sb = memref.alloc() : memref<32xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%sa, %b=%sb) : memref<64xbf16, 2>, memref<32xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c8 = arith.constant 8 : index
          %c16 = arith.constant 16 : index
          %c32 = arith.constant 32 : index
          %cst = arith.constant 2.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          linalg.fill ins(%cst : bf16) outs(%a : memref<64xbf16, 2>)
          linalg.fill ins(%cst : bf16) outs(%b : memref<32xbf16, 2>)
          %priv = memref.alloc() : memref<16xbf16, 2>
          scf.for %i = %c0 to %c2 step %c1_1 {
            %pa0 = arith.muli %i, %c32 : index
            %r:2 = scf.for %j = %c0 to %c2 step %c1_1 iter_args(%pa = %pa0, %pb = %c0) -> (index, index) {
              %va = vector.transfer_read %a[%pa], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
              %vb = vector.transfer_read %b[%pb], %cst0 {in_bounds = [true]} : memref<32xbf16, 2>, vector<8xbf16>
              vector.transfer_write %va, %priv[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, 2>
              vector.transfer_write %vb, %priv[%c8] {in_bounds = [true]} : vector<8xbf16>, memref<16xbf16, 2>
              %na = arith.addi %pa, %c16 : index
              %nb = arith.addi %pb, %i : index
              scf.yield %na, %nb : index, index
            }
          }
          func.call @sink(%priv) : (memref<16xbf16, 2>) -> ()
          memref.dealloc %priv : memref<16xbf16, 2>
          air.herd_terminator
        }
        memref.dealloc %sa : memref<64xbf16, 2>
        memref.dealloc %sb : memref<32xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
