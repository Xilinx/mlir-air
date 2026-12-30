//===- air_split_l2_memref_multiplexed_split_both.mlir ---------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// One time-multiplexed channel, @as_out, carries a row of A (2x64) and then
// a row of S (2x32) to each core. Both buffers are sent out one row per
// channel instance, so both are split by row. The first put on @as_out is one
// of A's; S's split must come from S's own puts.

// CHECK-LABEL: func.func @multiplexed_split_both
// CHECK-NOT: memref.alloc() : memref<2x64xbf16, 1>
// CHECK-NOT: memref.alloc() : memref<2x32xbf16, 1>
// CHECK-DAG: air.execute -> (memref<1x64xbf16, 1>)
// CHECK-DAG: air.execute -> (memref<1x64xbf16, 1>)
// CHECK-DAG: air.execute -> (memref<1x32xbf16, 1>)
// CHECK-DAG: air.execute -> (memref<1x32xbf16, 1>)
// CHECK: air.channel.put {{.*}} @as_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x64xbf16, 1>)
// CHECK-NEXT: air.channel.put {{.*}} @as_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x32xbf16, 1>)
// CHECK-NEXT: air.channel.put {{.*}} @as_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x64xbf16, 1>)
// CHECK-NEXT: air.channel.put {{.*}} @as_out[{{.*}}] ({{.*}}) {{.*}} : (memref<1x32xbf16, 1>)
// CHECK-NOT: memref<2x32xbf16, 1>

air.channel @a_in [1, 1]
air.channel @s_in [1, 1]
air.channel @as_out [2, 1]
func.func @multiplexed_split_both(%arg0: memref<128xbf16>, %arg1: memref<64xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%l) in (%ls=%c1) args(%a3=%arg0, %s3=%arg1) : memref<128xbf16>, memref<64xbf16> {
    %c0_l = arith.constant 0 : index
    %c1_l = arith.constant 1 : index
    %c64_l = arith.constant 64 : index
    %c128_l = arith.constant 128 : index
    %put_a = air.channel.put async @a_in[] (%a3[%c0_l] [%c128_l] [%c1_l]) : (memref<128xbf16>)
    %put_s = air.channel.put async @s_in[] (%s3[%c0_l] [%c64_l] [%c1_l]) : (memref<64xbf16>)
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
      %get_a = air.channel.get async [%ta] @a_in[] (%buf_a[] [] []) : (memref<2x64xbf16, 1>)
      %get_s = air.channel.get async [%ts] @s_in[] (%buf_s[] [] []) : (memref<2x32xbf16, 1>)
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
