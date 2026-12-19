//===- split_launch_for_padding_elementwise.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding -split-input-file | FileCheck %s

// out = fma(x, y, z) over 100 elements in 64-element tiles: the last tile has
// 36. Each tile reaches L2 as four 16-element parts, one per shim channel,
// their offsets the tile's plus 16, 32 and 48 (as air-split-l2-memref leaves
// them). All three inputs follow the launch's dimension 0, whatever their
// argument position. In the boundary tile parts 0 and 1 are whole, part 2
// has 4 elements (padded by 12 on its way to L1) and part 3 lies past the
// end: it reads the tile's first part instead, and its output is not written.

// CHECK-LABEL: func.func @fma
// CHECK: air.launch
// CHECK: air.launch
// CHECK: air.channel.put {{.*}} @x_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[X0:[0-9]+]]] [%c16
// CHECK: air.channel.put {{.*}} @x_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [%c16
// CHECK: air.channel.put {{.*}} @x_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [4]
// CHECK: air.channel.put {{.*}} @x_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[X0]]] [%c16
// CHECK: air.channel.put {{.*}} @y_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[Y0:[0-9]+]]] [%c16
// CHECK: air.channel.put {{.*}} @y_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [%c16
// CHECK: air.channel.put {{.*}} @y_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [4]
// CHECK: air.channel.put {{.*}} @y_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[Y0]]] [%c16
// CHECK: air.channel.put {{.*}} @z_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[Z0:[0-9]+]]] [%c16
// CHECK: air.channel.put {{.*}} @z_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [%c16
// CHECK: air.channel.put {{.*}} @z_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%{{[0-9]+}}] [4]
// CHECK: air.channel.put {{.*}} @z_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%[[Z0]]] [%c16
// CHECK: air.channel.get {{.*}} @out_l3_m_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] ({{.*}} [%c16
// CHECK: air.channel.get {{.*}} @out_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] ({{.*}} [%c16
// CHECK: air.channel.get {{.*}} @out_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] ({{.*}} [4]
// CHECK-NOT: @out_l3_m_boundary[%c3
// CHECK: air.segment
// CHECK: air.channel.get {{.*}} @x_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}] [%c4{{[_0-9]*}}] [%c1
// CHECK: air.channel.put {{.*}} @x_l2l1_2_m_boundary[] (%{{.*}}[0] [4] [1]) {pad_after = array<i32: 12>
// CHECK: air.channel.get {{.*}} @x_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[0] [16] [1])
// CHECK: air.channel.get {{.*}} @y_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}] [%c4{{[_0-9]*}}] [%c1
// CHECK: air.channel.put {{.*}} @y_l2l1_2_m_boundary[] (%{{.*}}[0] [4] [1]) {pad_after = array<i32: 12>
// CHECK: air.channel.get {{.*}} @y_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[0] [16] [1])
// CHECK: air.channel.get {{.*}} @z_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c0{{[_0-9]*}}] [%c4{{[_0-9]*}}] [%c1
// CHECK: air.channel.put {{.*}} @z_l2l1_2_m_boundary[] (%{{.*}}[0] [4] [1]) {pad_after = array<i32: 12>
// CHECK: air.channel.get {{.*}} @z_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[0] [16] [1])
// CHECK: air.channel.put {{.*}} @out_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[0] [4] [1])
// CHECK-NOT: @out_l3_m_boundary[%c3

#part1 = affine_map<()[s0] -> (s0 + 16)>
#part2 = affine_map<()[s0] -> (s0 + 32)>
#part3 = affine_map<()[s0] -> (s0 + 48)>
module {
  air.channel @x_l3 [4, 1]
  air.channel @y_l3 [4, 1]
  air.channel @z_l3 [4, 1]
  air.channel @out_l3 [4, 1]
  air.channel @x_l2l1_0 [1, 1]
  air.channel @x_l2l1_1 [1, 1]
  air.channel @x_l2l1_2 [1, 1]
  air.channel @x_l2l1_3 [1, 1]
  air.channel @y_l2l1_0 [1, 1]
  air.channel @y_l2l1_1 [1, 1]
  air.channel @y_l2l1_2 [1, 1]
  air.channel @y_l2l1_3 [1, 1]
  air.channel @z_l2l1_0 [1, 1]
  air.channel @z_l2l1_1 [1, 1]
  air.channel @z_l2l1_2 [1, 1]
  air.channel @z_l2l1_3 [1, 1]
  func.func @fma(%x: memref<*xf32>, %y: memref<*xf32>, %z: memref<*xf32>, %out: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%i, %j, %k) in (%si=%c2, %sj=%c1, %sk=%c1) args(%ax=%x, %ay=%y, %az=%z, %aout=%out) : memref<*xf32>, memref<*xf32>, memref<*xf32>, memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 0, 1>, air.tile_sizes = array<i64: 64, 1>} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c16 = arith.constant 16 : index
      %c64 = arith.constant 64 : index
      %off = arith.muli %i, %c64 : index
      %off1 = affine.apply #part1()[%off]
      %off2 = affine.apply #part2()[%off]
      %off3 = affine.apply #part3()[%off]
      %x0 = air.channel.put async @x_l3[%c0, %c0] (%ax[%off] [%c16] [%c1_0]) : (memref<*xf32>)
      %x1 = air.channel.put async @x_l3[%c1_0, %c0] (%ax[%off1] [%c16] [%c1_0]) : (memref<*xf32>)
      %x2 = air.channel.put async @x_l3[%c2_0, %c0] (%ax[%off2] [%c16] [%c1_0]) : (memref<*xf32>)
      %x3 = air.channel.put async @x_l3[%c3_0, %c0] (%ax[%off3] [%c16] [%c1_0]) : (memref<*xf32>)
      %y0 = air.channel.put async @y_l3[%c0, %c0] (%ay[%off] [%c16] [%c1_0]) : (memref<*xf32>)
      %y1 = air.channel.put async @y_l3[%c1_0, %c0] (%ay[%off1] [%c16] [%c1_0]) : (memref<*xf32>)
      %y2 = air.channel.put async @y_l3[%c2_0, %c0] (%ay[%off2] [%c16] [%c1_0]) : (memref<*xf32>)
      %y3 = air.channel.put async @y_l3[%c3_0, %c0] (%ay[%off3] [%c16] [%c1_0]) : (memref<*xf32>)
      %z0 = air.channel.put async @z_l3[%c0, %c0] (%az[%off] [%c16] [%c1_0]) : (memref<*xf32>)
      %z1 = air.channel.put async @z_l3[%c1_0, %c0] (%az[%off1] [%c16] [%c1_0]) : (memref<*xf32>)
      %z2 = air.channel.put async @z_l3[%c2_0, %c0] (%az[%off2] [%c16] [%c1_0]) : (memref<*xf32>)
      %z3 = air.channel.put async @z_l3[%c3_0, %c0] (%az[%off3] [%c16] [%c1_0]) : (memref<*xf32>)
      // Part 3 first: whether a part is in the tile is read from the offsets
      // of all of them, including one already found to be outside.
      %o3 = air.channel.get async @out_l3[%c3_0, %c0] (%aout[%off3] [%c16] [%c1_0]) : (memref<*xf32>)
      %o0 = air.channel.get async @out_l3[%c0, %c0] (%aout[%off] [%c16] [%c1_0]) : (memref<*xf32>)
      %o1 = air.channel.get async @out_l3[%c1_0, %c0] (%aout[%off1] [%c16] [%c1_0]) : (memref<*xf32>)
      %o2 = air.channel.get async @out_l3[%c2_0, %c0] (%aout[%off2] [%c16] [%c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %x_buf0 = memref.alloc() : memref<16xf32, 1 : i32>
        %x_get0 = air.channel.get async @x_l3[%c0_s, %c0_s] (%x_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %x_put0 = air.channel.put async [%x_get0] @x_l2l1_0[] (%x_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %x_buf1 = memref.alloc() : memref<16xf32, 1 : i32>
        %x_get1 = air.channel.get async @x_l3[%c1_s, %c0_s] (%x_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %x_put1 = air.channel.put async [%x_get1] @x_l2l1_1[] (%x_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %x_buf2 = memref.alloc() : memref<16xf32, 1 : i32>
        %x_get2 = air.channel.get async @x_l3[%c2_s, %c0_s] (%x_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %x_put2 = air.channel.put async [%x_get2] @x_l2l1_2[] (%x_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %x_buf3 = memref.alloc() : memref<16xf32, 1 : i32>
        %x_get3 = air.channel.get async @x_l3[%c3_s, %c0_s] (%x_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %x_put3 = air.channel.put async [%x_get3] @x_l2l1_3[] (%x_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %y_buf0 = memref.alloc() : memref<16xf32, 1 : i32>
        %y_get0 = air.channel.get async @y_l3[%c0_s, %c0_s] (%y_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %y_put0 = air.channel.put async [%y_get0] @y_l2l1_0[] (%y_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %y_buf1 = memref.alloc() : memref<16xf32, 1 : i32>
        %y_get1 = air.channel.get async @y_l3[%c1_s, %c0_s] (%y_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %y_put1 = air.channel.put async [%y_get1] @y_l2l1_1[] (%y_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %y_buf2 = memref.alloc() : memref<16xf32, 1 : i32>
        %y_get2 = air.channel.get async @y_l3[%c2_s, %c0_s] (%y_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %y_put2 = air.channel.put async [%y_get2] @y_l2l1_2[] (%y_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %y_buf3 = memref.alloc() : memref<16xf32, 1 : i32>
        %y_get3 = air.channel.get async @y_l3[%c3_s, %c0_s] (%y_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %y_put3 = air.channel.put async [%y_get3] @y_l2l1_3[] (%y_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %z_buf0 = memref.alloc() : memref<16xf32, 1 : i32>
        %z_get0 = air.channel.get async @z_l3[%c0_s, %c0_s] (%z_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %z_put0 = air.channel.put async [%z_get0] @z_l2l1_0[] (%z_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %z_buf1 = memref.alloc() : memref<16xf32, 1 : i32>
        %z_get1 = air.channel.get async @z_l3[%c1_s, %c0_s] (%z_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %z_put1 = air.channel.put async [%z_get1] @z_l2l1_1[] (%z_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %z_buf2 = memref.alloc() : memref<16xf32, 1 : i32>
        %z_get2 = air.channel.get async @z_l3[%c2_s, %c0_s] (%z_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %z_put2 = air.channel.put async [%z_get2] @z_l2l1_2[] (%z_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %z_buf3 = memref.alloc() : memref<16xf32, 1 : i32>
        %z_get3 = air.channel.get async @z_l3[%c3_s, %c0_s] (%z_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %z_put3 = air.channel.put async [%z_get3] @z_l2l1_3[] (%z_buf3[] [] []) : (memref<16xf32, 1 : i32>)
        %out_buf0 = memref.alloc() : memref<16xf32, 1 : i32>
        %out_put0 = air.channel.put async @out_l3[%c0_s, %c0_s] (%out_buf0[] [] []) : (memref<16xf32, 1 : i32>)
        %out_buf1 = memref.alloc() : memref<16xf32, 1 : i32>
        %out_put1 = air.channel.put async @out_l3[%c1_s, %c0_s] (%out_buf1[] [] []) : (memref<16xf32, 1 : i32>)
        %out_buf2 = memref.alloc() : memref<16xf32, 1 : i32>
        %out_put2 = air.channel.put async @out_l3[%c2_s, %c0_s] (%out_buf2[] [] []) : (memref<16xf32, 1 : i32>)
        %out_buf3 = memref.alloc() : memref<16xf32, 1 : i32>
        %out_put3 = air.channel.put async @out_l3[%c3_s, %c0_s] (%out_buf3[] [] []) : (memref<16xf32, 1 : i32>)
      }
    }
    return
  }
}

// -----

// A tile of one row repeated: each shim's part reads that row again (stride
// 0 along the padded dimension), so none of them lies past the end, whatever
// its offset there.

// CHECK-LABEL: func.func @repeat
// CHECK: air.channel.put {{.*}} @a_l3_m_boundary[%c1{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c8{{[_0-9]*}}, %{{[0-9]+}}] [%c8
// CHECK: air.channel.put {{.*}} @a_l3_m_boundary[%c2{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c16{{[_0-9]*}}, %{{[0-9]+}}] [%c8
// CHECK: air.channel.put {{.*}} @a_l3_m_boundary[%c3{{[_0-9]*}}, %c0{{[_0-9]*}}] (%{{.*}}[%c24{{[_0-9]*}}, %{{[0-9]+}}] [%c8

#row = affine_map<()[s0] -> (s0 * 2)>
module {
  air.channel @a_l3 [4, 1]
  air.channel @a_l2l1 [4, 1]
  func.func @repeat(%a: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    air.launch (%i, %j, %k) in (%si=%c1, %sj=%c1, %sk=%c1) args(%aa=%a) : memref<*xf32> attributes {air.actual_sizes = array<i64: 1, 0, 1>, air.tile_sizes = array<i64: 32, 1>} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c8 = arith.constant 8 : index
      %c16 = arith.constant 16 : index
      %c24 = arith.constant 24 : index
      %t = affine.apply #row()[%i]
      %p0 = air.channel.put async @a_l3[%c0, %c0] (%aa[%c0, %t] [%c8, %c16] [%c0, %c1_0]) : (memref<*xf32>)
      %p1 = air.channel.put async @a_l3[%c1_0, %c0] (%aa[%c8, %t] [%c8, %c16] [%c0, %c1_0]) : (memref<*xf32>)
      %p2 = air.channel.put async @a_l3[%c2, %c0] (%aa[%c16, %t] [%c8, %c16] [%c0, %c1_0]) : (memref<*xf32>)
      %p3 = air.channel.put async @a_l3[%c3, %c0] (%aa[%c24, %t] [%c8, %c16] [%c0, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %b0 = memref.alloc() : memref<8x16xf32, 1 : i32>
        %b1 = memref.alloc() : memref<8x16xf32, 1 : i32>
        %b2 = memref.alloc() : memref<8x16xf32, 1 : i32>
        %b3 = memref.alloc() : memref<8x16xf32, 1 : i32>
        %g0 = air.channel.get async @a_l3[%c0_s, %c0_s] (%b0[] [] []) : (memref<8x16xf32, 1 : i32>)
        %g1 = air.channel.get async @a_l3[%c1_s, %c0_s] (%b1[] [] []) : (memref<8x16xf32, 1 : i32>)
        %g2 = air.channel.get async @a_l3[%c2_s, %c0_s] (%b2[] [] []) : (memref<8x16xf32, 1 : i32>)
        %g3 = air.channel.get async @a_l3[%c3_s, %c0_s] (%b3[] [] []) : (memref<8x16xf32, 1 : i32>)
      }
    }
    return
  }
}
