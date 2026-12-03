//===- per_core_view_many_transfers_shared.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' -verify-diagnostics

// As per_core_view_many_transfers.mlir, with one more transfer that every core
// makes into slice [0, 0]: the cores' elements overlap, so the buffer is one
// the cores share. Counting transfers of one pattern once must not hide it.

module {
  air.channel @chan_in [1, 1] {broadcast_shape = [4, 4]}
  func.func private @use(memref<64x64xbf16, strided<[64, 1], offset: ?>, 2>) attributes {link_with = "use.o", llvm.emit_c_interface}
  func.func @one_transfer_overlaps(%arg0: memref<4096xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%a=%arg0) : memref<4096xbf16> {
      air.channel.put @chan_in[] (%a[] [] []) : (memref<4096xbf16>)
      air.segment @seg {
        %c4 = arith.constant 4 : index
        // expected-error@+2 {{L1 buffer is shared by 16 cores}}
        // expected-note@+1 {{cores at}}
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
          air.channel.get @chan_in[%tx, %ty] (%hs[%c0, %c0, %c0, %c0] [%c1_h, %c1_h, %c64, %c64] [%c16384, %c4096, %c64, %c1_h]) : (memref<4x4x64x64xbf16, 2>)
          func.call @use(%v) : (memref<64x64xbf16, strided<[64, 1], offset: ?>, 2>) -> ()
        }
        memref.dealloc %s : memref<4x4x64x64xbf16, 2>
      }
    }
    return
  }
}
