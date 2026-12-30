//===- air_split_l2_memref_iv_split_dim.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// A (3x64) is sent out one row per channel instance. Row 0 goes as a
// transposed view, whose first offset walks the columns. Rows 1 and 2 go from
// an scf.parallel whose induction variable is both the channel index and the
// row offset. That offset picks the split, so its dimension has to be read
// through the strides of the parallel's put, not the transposed one: A is
// split by row.

// CHECK-LABEL: func.func @iv_split_dim
// CHECK-NOT: memref.alloc() : memref<3x
// CHECK-COUNT-3: memref.alloc() : memref<1x64xbf16, 1>
// CHECK-NOT: memref.alloc() : memref<3x
// CHECK: air.channel.put {{.*}} @a_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x64xbf16, 1>)
// CHECK: air.channel.put {{.*}} @a_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x64xbf16, 1>)
// CHECK: air.channel.put {{.*}} @a_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x64xbf16, 1>)

air.channel @a_in [1, 1]
air.channel @a_out [3, 1]
func.func @iv_split_dim(%arg0: memref<192xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%l) in (%ls=%c1) args(%a3=%arg0) : memref<192xbf16> {
    %c0_l = arith.constant 0 : index
    %c1_l = arith.constant 1 : index
    %c128_l = arith.constant 192 : index
    %put_a = air.channel.put async @a_in[] (%a3[%c0_l] [%c128_l] [%c1_l]) : (memref<192xbf16>)
    %1 = air.segment @seg async {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c64 = arith.constant 64 : index
      %ta, %buf_a = air.execute -> (memref<3x64xbf16, 1>) {
        %a = memref.alloc() : memref<3x64xbf16, 1>
        air.execute_terminator %a : memref<3x64xbf16, 1>
      }
      %get_a = air.channel.get async [%ta] @a_in[] (%buf_a[] [] []) : (memref<3x64xbf16, 1>)
      %put_0 = air.channel.put async [%get_a] @a_out[%c0, %c0] (%buf_a[%c0, %c0] [%c64, %c1_s] [%c1_s, %c64]) : (memref<3x64xbf16, 1>)
      %put_1 = scf.parallel (%i) = (%c1_s) to (%c3) step (%c1_s) init (%get_a) -> !air.async.token {
        %p = air.channel.put async [%get_a] @a_out[%i, %c0] (%buf_a[%i, %c0] [%c1_s, %c64] [%c64, %c1_s]) : (memref<3x64xbf16, 1>)
        scf.reduce(%p : !air.async.token) {
        ^bb0(%x: !air.async.token, %y: !air.async.token):
          %w = air.wait_all async [%x, %y]
          scf.reduce.return %w : !air.async.token
        }
      }
      %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c3, %sy=%c1_s) {
        %tl, %l1 = air.execute -> (memref<64xbf16, 2>) {
          %a = memref.alloc() : memref<64xbf16, 2>
          air.execute_terminator %a : memref<64xbf16, 2>
        }
        %g0 = air.channel.get async [%tl] @a_out[%tx, %ty] (%l1[] [] []) : (memref<64xbf16, 2>)
        %dl = air.execute [%g0] {
          memref.dealloc %l1 : memref<64xbf16, 2>
        }
      }
    }
  }
  return
}
