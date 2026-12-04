//===- split_launch_for_padding_output.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding | FileCheck %s

// A boundary tile's output transfers carry only the rows and columns inside
// the actual sizes, so nothing is written past the end of a row or of the
// output.
//
// M=440, N=500, tile 256x128: the last M tile has 184 rows, the last N tile
// 116 columns. The output tile goes out through four shims of 64 rows each,
// each L2 buffer sent whole. In the last M tile, shims 0 and 1 carry 64 rows,
// shim 2 carries 56 and shim 3 none. Shim 3's transfers are removed, and
// their users wait on their dependencies instead.

module {
  air.channel @channel_C [4, 1]
  func.func @output(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 440, 500, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c192 = arith.constant 192 : index
      %c256 = arith.constant 256 : index
      %c500 = arith.constant 500 : index
      %offset_m = arith.muli %arg1, %c256 : index
      %offset_n = arith.muli %arg2, %c128 : index
      %rows = arith.muli %offset_m, %c500 : index
      %offset = arith.addi %rows, %offset_n : index

      // L2->L3 output channel.get (launch level, shim S2MM)
      %g0 = air.channel.get async @channel_C[%c0_0, %c0_0] (%arg7[%c0_0, %offset] [%c64, %c128] [%c500, %c1_0]) {id = 1 : i32} : (memref<*xf32>)
      %g1 = air.channel.get async @channel_C[%c1_0, %c0_0] (%arg7[%c64, %offset] [%c64, %c128] [%c500, %c1_0]) {id = 2 : i32} : (memref<*xf32>)
      %g2 = air.channel.get async @channel_C[%c2_0, %c0_0] (%arg7[%c128, %offset] [%c64, %c128] [%c500, %c1_0]) {id = 3 : i32} : (memref<*xf32>)
      %g3 = air.channel.get async @channel_C[%c3_0, %c0_0] (%arg7[%c192, %offset] [%c64, %c128] [%c500, %c1_0]) {id = 4 : i32} : (memref<*xf32>)
      %done = air.wait_all async [%g0, %g1, %g2, %g3]

      air.segment @output_0 {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %b0 = memref.alloc() : memref<64x128xf32, 1>
        %b1 = memref.alloc() : memref<64x128xf32, 1>
        %b2 = memref.alloc() : memref<64x128xf32, 1>
        %b3 = memref.alloc() : memref<64x128xf32, 1>
        // L2->L3 output channel.put (segment level, memtile MM2S)
        %p0 = air.channel.put async @channel_C[%c0_s, %c0_s] (%b0[] [] []) {id = 5 : i32} : (memref<64x128xf32, 1>)
        %p1 = air.channel.put async @channel_C[%c1_s, %c0_s] (%b1[] [] []) {id = 6 : i32} : (memref<64x128xf32, 1>)
        %p2 = air.channel.put async @channel_C[%c2_s, %c0_s] (%b2[] [] []) {id = 7 : i32} : (memref<64x128xf32, 1>)
        %p3 = air.channel.put async @channel_C[%c3_s, %c0_s] (%b3[] [] []) {id = 8 : i32} : (memref<64x128xf32, 1>)
        %sent = air.wait_all async [%p0, %p1, %p2, %p3]
      }
    }
    return
  }
}

// Interior tiles are whole.
// CHECK-LABEL: func.func @output
// CHECK: air.launch
// CHECK: channel.get {{.*}} @channel_C_interior[{{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.put {{.*}} @channel_C_interior[{{.*}}] (%{{.*}}[] [] [])

// The last M tile: shims 0 and 1 whole, shim 2 clipped to 56 rows on both
// sides, shim 3 gone.
// CHECK: air.launch
// CHECK: channel.get {{.*}} @channel_C_m_boundary[%c0{{[_0-9]*}}, {{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @channel_C_m_boundary[%c1{{[_0-9]*}}, {{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @channel_C_m_boundary[%c2{{[_0-9]*}}, {{.*}}] ({{.*}} [56, 128] [%c500{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK-NOT: @channel_C_m_boundary[%c3
// CHECK: %[[W:.*]] = air.wait_all async
// CHECK: air.wait_all async [{{.*}}%[[W]]]
// CHECK: air.segment
// CHECK: channel.put {{.*}} @channel_C_m_boundary[%c0{{[_0-9]*}}, {{.*}}] (%{{.*}}[] [] [])
// CHECK: channel.put {{.*}} @channel_C_m_boundary[%c1{{[_0-9]*}}, {{.*}}] (%{{.*}}[] [] [])
// CHECK: channel.put {{.*}} @channel_C_m_boundary[%c2{{[_0-9]*}}, {{.*}}] (%{{.*}}[0, 0] [56, 128] [128, 1])
// CHECK-NOT: @channel_C_m_boundary[%c3

// The last N tile: every shim clipped to 116 columns.
// CHECK: air.launch
// CHECK-COUNT-4: channel.get {{.*}} @channel_C_n_boundary[{{.*}}] ({{.*}} [64, 116] [%c500{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK-COUNT-4: channel.put {{.*}} @channel_C_n_boundary[{{.*}}] (%{{.*}}[0, 0] [64, 116] [128, 1])

// The corner tile: clipped in both dimensions.
// CHECK: air.launch
// CHECK: channel.get {{.*}} @channel_C_corner[%c0{{[_0-9]*}}, {{.*}}] ({{.*}} [64, 116]
// CHECK: channel.get {{.*}} @channel_C_corner[%c1{{[_0-9]*}}, {{.*}}] ({{.*}} [64, 116]
// CHECK: channel.get {{.*}} @channel_C_corner[%c2{{[_0-9]*}}, {{.*}}] ({{.*}} [56, 116]
// CHECK-NOT: @channel_C_corner[%c3
// CHECK: channel.put {{.*}} @channel_C_corner[%c0{{[_0-9]*}}, {{.*}}] (%{{.*}}[0, 0] [64, 116] [128, 1])
// CHECK: channel.put {{.*}} @channel_C_corner[%c1{{[_0-9]*}}, {{.*}}] (%{{.*}}[0, 0] [64, 116] [128, 1])
// CHECK: channel.put {{.*}} @channel_C_corner[%c2{{[_0-9]*}}, {{.*}}] (%{{.*}}[0, 0] [56, 116] [128, 1])
// CHECK-NOT: @channel_C_corner[%c3
