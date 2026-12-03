//===- per_core_view_many_transfers.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// An L1 buffer allocated outside a 4x4 herd. Each core writes its own [tx, ty]
// slice many times through the same pattern and reads it through a view. The
// cores touch disjoint elements, so each core gets a copy. Transfers of one
// view through one pattern are enumerated once, so their number does not
// exhaust the analysis.

// CHECK-COUNT-16: aie.buffer({{.*}}) {{.*}}: memref<4x4x64x64xbf16, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<4x4x64x64xbf16, 2>
// CHECK: func.func @many_transfers

module {
  air.channel @chan_in [1, 1] {broadcast_shape = [4, 4]}
  func.func private @use(memref<64x64xbf16, strided<[64, 1], offset: ?>, 2>) attributes {link_with = "use.o", llvm.emit_c_interface}
  func.func @many_transfers(%arg0: memref<4096xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%a=%arg0) : memref<4096xbf16> {
      air.channel.put @chan_in[] (%a[] [] []) : (memref<4096xbf16>)
      air.segment @seg {
        %c4 = arith.constant 4 : index
        %s = memref.alloc() : memref<4x4x64x64xbf16, 2>
        air.herd @herd tile (%tx, %ty) in (%sx=%c4, %sy=%c4) args(%hs=%s) : memref<4x4x64x64xbf16, 2> attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c4096 = arith.constant 4096 : index
          %c16384 = arith.constant 16384 : index
          %v = memref.subview %hs[%tx, %ty, 0, 0] [1, 1, 64, 64] [1, 1, 1, 1] : memref<4x4x64x64xbf16, 2> to memref<64x64xbf16, strided<[64, 1], offset: ?>, 2>
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          air.channel.get @chan_in[%tx, %ty] (%hs[%tx, %ty, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          func.call @use(%v) : (memref<64x64xbf16, strided<[64, 1], offset: ?>, 2>) -> ()
        }
        memref.dealloc %s : memref<4x4x64x64xbf16, 2>
      }
    }
    return
  }
}
