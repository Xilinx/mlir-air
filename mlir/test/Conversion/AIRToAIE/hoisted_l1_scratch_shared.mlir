//===- hoisted_l1_scratch_shared.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// Every core of a 1x4 herd fills an L1 buffer allocated outside the herd and
// then reads it. The buffer is one buffer the cores share, and no tile has
// memory affinity with all four cores.
// RUN: not air-opt %s -split-input-file -air-to-aie='device=npu2 row-offset=2' 2>&1 | FileCheck %s

// The segment reads the buffer after the herd.
// CHECK: error: {{.*}}L1 buffer is shared by 4 cores, but no tile has legal memory affinity with all of them
module {
  air.channel @out [1, 1]
  func.func private @sink(memref<16xbf16, 2>) attributes {link_with = "sink.o", llvm.emit_c_interface}
  func.func @read_after_herd() {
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
        air.channel.put @out[] (%scratch[] [] []) : (memref<64xbf16, 2>)
        memref.dealloc %scratch : memref<64xbf16, 2>
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}

// -----

// The cores pass data to one another through a channel inside the herd.
// CHECK: error: {{.*}}L1 buffer is shared by 4 cores, but no tile has legal memory affinity with all of them
#not_last = affine_set<()[s0] : (-s0 + 2 >= 0)>
#not_first = affine_set<()[s0] : (s0 - 1 >= 0)>
module {
  air.channel @next [1, 4]
  func.func private @sink(memref<16xbf16, 2>) attributes {link_with = "sink.o", llvm.emit_c_interface}
  func.func @cores_synchronise() {
    %c1 = arith.constant 1 : index
    air.launch (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      air.segment @segment_0 {
        %scratch = memref.alloc() : memref<64xbf16, 2>
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        air.herd @h tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%sbuf=%scratch) : memref<64xbf16, 2> attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %cst = arith.constant 2.0 : bf16
          %cst0 = arith.constant 0.0 : bf16
          %priv = memref.alloc() : memref<16xbf16, 2>
          linalg.fill ins(%cst : bf16) outs(%sbuf : memref<64xbf16, 2>)
          affine.if #not_first()[%ty] {
            %prev = arith.subi %ty, %c1_1 : index
            air.channel.get @next[%tx, %prev] (%priv[] [] []) : (memref<16xbf16, 2>)
          }
          affine.if #not_last()[%ty] {
            air.channel.put @next[%tx, %ty] (%priv[] [] []) : (memref<16xbf16, 2>)
          }
          %v = vector.transfer_read %sbuf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2>, vector<16xbf16>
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

// Nothing reads the buffer after the herd, and the cores do not signal one
// another.
// CHECK: error: {{.*}}L1 buffer is shared by 4 cores, but no tile has legal memory affinity with all of them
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
