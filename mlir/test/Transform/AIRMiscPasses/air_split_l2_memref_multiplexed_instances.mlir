//===- air_split_l2_memref_multiplexed_instances.mlir ----------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// A (2x64) and S (2x32) are filled from the host over two instances of
// @as_in, A on [0, 0] and S on [1, 0]. The host puts S first and the memtile
// gets A first; that is fine, since each instance has its own order. When a
// buffer is split by row, the host put on the same instance is split with it:
// S's put into two rows of 32, A's into two rows of 64.

// CHECK-LABEL: func.func @multiplexed_instances
// CHECK: air.launch
// CHECK: air.channel.put {{.*}} (%{{.*}}[%c0{{.*}}, %c0{{.*}}] [%c1{{.*}}, %c32{{.*}}] [%c32{{.*}}, %c1{{.*}}]) {{.*}} : (memref<64xbf16>)
// CHECK-NEXT: air.channel.put {{.*}} (%{{.*}}[%c1{{.*}}, %c0{{.*}}] [%c1{{.*}}, %c32{{.*}}] [%c32{{.*}}, %c1{{.*}}]) {{.*}} : (memref<64xbf16>)
// CHECK: air.channel.put {{.*}} (%{{.*}}[%c0{{.*}}, %c0{{.*}}] [%c1{{.*}}, %c64{{.*}}] [%c64{{.*}}, %c1{{.*}}]) {{.*}} : (memref<128xbf16>)
// CHECK-NEXT: air.channel.put {{.*}} (%{{.*}}[%c1{{.*}}, %c0{{.*}}] [%c1{{.*}}, %c64{{.*}}] [%c64{{.*}}, %c1{{.*}}]) {{.*}} : (memref<128xbf16>)
// CHECK-NOT: air.channel.put
// CHECK: air.segment

air.channel @as_in [2, 1]
air.channel @as_out [2, 1]
func.func @multiplexed_instances(%arg0: memref<128xbf16>, %arg1: memref<64xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%l) in (%ls=%c1) args(%a3=%arg0, %s3=%arg1) : memref<128xbf16>, memref<64xbf16> {
    %c0_l = arith.constant 0 : index
    %c1_l = arith.constant 1 : index
    %c64_l = arith.constant 64 : index
    %c128_l = arith.constant 128 : index
    %put_s = air.channel.put async @as_in[%c1_l, %c0_l] (%s3[%c0_l] [%c64_l] [%c1_l]) : (memref<64xbf16>)
    %put_a = air.channel.put async @as_in[%c0_l, %c0_l] (%a3[%c0_l] [%c128_l] [%c1_l]) : (memref<128xbf16>)
    %1 = air.segment @seg async {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %ta, %buf_a = air.execute -> (memref<2x64xbf16, 1>) {
        %a = memref.alloc() : memref<2x64xbf16, 1>
        air.execute_terminator %a : memref<2x64xbf16, 1>
      }
      %ts, %buf_s = air.execute -> (memref<2x32xbf16, 1>) {
        %a = memref.alloc() : memref<2x32xbf16, 1>
        air.execute_terminator %a : memref<2x32xbf16, 1>
      }
      %get_a = air.channel.get async [%ta] @as_in[%c0, %c0] (%buf_a[] [] []) : (memref<2x64xbf16, 1>)
      %get_s = air.channel.get async [%ts] @as_in[%c1_s, %c0] (%buf_s[] [] []) : (memref<2x32xbf16, 1>)
      // Each instance of @as_out: a row of A, then a row of S.
      %put_a0 = air.channel.put async [%get_a] @as_out[%c0, %c0] (%buf_a[%c0, %c0] [%c1_s, %c64] [%c64, %c1_s]) : (memref<2x64xbf16, 1>)
      %put_s0 = air.channel.put async [%get_s, %put_a0] @as_out[%c0, %c0] (%buf_s[%c0, %c0] [%c1_s, %c32] [%c32, %c1_s]) : (memref<2x32xbf16, 1>)
      %put_a1 = air.channel.put async [%get_a] @as_out[%c1_s, %c0] (%buf_a[%c1_s, %c0] [%c1_s, %c64] [%c64, %c1_s]) : (memref<2x64xbf16, 1>)
      %put_s1 = air.channel.put async [%get_s, %put_a1] @as_out[%c1_s, %c0] (%buf_s[%c1_s, %c0] [%c1_s, %c32] [%c32, %c1_s]) : (memref<2x32xbf16, 1>)
      %h = air.herd @herd_0 async tile (%tx, %ty) in (%sx=%c2, %sy=%c1_s) {
        %tl, %l1a = air.execute -> (memref<64xbf16, 2>) {
          %a = memref.alloc() : memref<64xbf16, 2>
          air.execute_terminator %a : memref<64xbf16, 2>
        }
        %tm, %l1s = air.execute -> (memref<32xbf16, 2>) {
          %a = memref.alloc() : memref<32xbf16, 2>
          air.execute_terminator %a : memref<32xbf16, 2>
        }
        %g0 = air.channel.get async [%tl] @as_out[%tx, %ty] (%l1a[] [] []) : (memref<64xbf16, 2>)
        %g1 = air.channel.get async [%tm, %g0] @as_out[%tx, %ty] (%l1s[] [] []) : (memref<32xbf16, 2>)
        %dl = air.execute [%g1] {
          memref.dealloc %l1a : memref<64xbf16, 2>
          memref.dealloc %l1s : memref<32xbf16, 2>
        }
      }
    }
  }
  return
}
