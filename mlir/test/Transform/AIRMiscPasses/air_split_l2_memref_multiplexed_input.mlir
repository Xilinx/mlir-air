//===- air_split_l2_memref_multiplexed_input.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s --air-split-l2-memref="tiles-per-l2-tile=1" | FileCheck %s

// Two L2 buffers, A (2x64) and S (2x32), are filled from the host over one
// time-multiplexed channel, @as_in: A first, then S. Each buffer is split by
// row, so each host put is split into two halves. The k-th put on @as_in
// pairs with the k-th get, so splitting A splits only A's put and splitting
// S only S's: the host ends up with exactly four puts.

// CHECK-LABEL: func.func @multiplexed_input
// CHECK: air.launch
// CHECK: air.channel.put {{.*}} @[[CH:.*]][%c0{{.*}}, %c0{{.*}}] (%{{.*}}) {{.*}} : (memref<128xbf16>)
// CHECK-NEXT: air.channel.put {{.*}} @[[CH]][%c1{{.*}}, %c0{{.*}}] (%{{.*}}) {{.*}} : (memref<128xbf16>)
// CHECK-NOT: memref<128xbf16>)
// CHECK: air.channel.put {{.*}} @[[CH]][%c0{{.*}}, %c0{{.*}}] (%{{.*}}) {{.*}} : (memref<64xbf16>)
// CHECK-NEXT: air.channel.put {{.*}} @[[CH]][%c1{{.*}}, %c0{{.*}}] (%{{.*}}) {{.*}} : (memref<64xbf16>)
// CHECK-NOT: air.channel.put
// CHECK: air.segment
// CHECK-COUNT-2: air.channel.get {{.*}} : (memref<1x64xbf16, 1>)
// CHECK-COUNT-2: air.channel.get {{.*}} : (memref<1x32xbf16, 1>)

air.channel @as_in [1, 1]
air.channel @as_out [2, 1]
func.func @multiplexed_input(%arg0: memref<128xbf16>, %arg1: memref<64xbf16>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%l) in (%ls=%c1) args(%a3=%arg0, %s3=%arg1) : memref<128xbf16>, memref<64xbf16> {
    %c0_l = arith.constant 0 : index
    %c1_l = arith.constant 1 : index
    %c64_l = arith.constant 64 : index
    %c128_l = arith.constant 128 : index
    // A, then S, on one channel.
    %put_a = air.channel.put async @as_in[] (%a3[%c0_l] [%c128_l] [%c1_l]) : (memref<128xbf16>)
    %put_s = air.channel.put async [%put_a] @as_in[] (%s3[%c0_l] [%c64_l] [%c1_l]) : (memref<64xbf16>)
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
      %get_a = air.channel.get async [%ta] @as_in[] (%buf_a[] [] []) : (memref<2x64xbf16, 1>)
      %get_s = air.channel.get async [%ts, %get_a] @as_in[] (%buf_s[] [] []) : (memref<2x32xbf16, 1>)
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
