//===- split_launch_for_padding_output_cases.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-split-launch-for-padding -split-input-file -verify-diagnostics | FileCheck %s

// Output clipping beyond split_launch_for_padding_output.mlir: other ways of
// slicing the output tile, and the outputs left unclipped with a warning.

// The output tile (64x128) is sliced along N over a [1, 4] channel, 32
// columns per shim. N=500: the last N tile has 116 columns, so slices 0-2
// stay whole and slice 3 keeps 20 columns.

// CHECK-LABEL: func.func @n_slices
// CHECK: air.launch
// CHECK: air.launch
// CHECK: channel.get {{.*}} @chan_n_boundary[%c0{{[_0-9]*}}, %c0{{[_0-9]*}}] ({{.*}} [%c64{{[_0-9]*}}, %c32{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_n_boundary[%c0{{[_0-9]*}}, %c1{{[_0-9]*}}] ({{.*}} [%c64{{[_0-9]*}}, %c32{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_n_boundary[%c0{{[_0-9]*}}, %c2{{[_0-9]*}}] ({{.*}} [%c64{{[_0-9]*}}, %c32{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_n_boundary[%c0{{[_0-9]*}}, %c3{{[_0-9]*}}] ({{.*}} [64, 20] [%c500{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.segment
// CHECK: channel.put {{.*}} @chan_n_boundary[%c0{{[_0-9]*}}, %c3{{[_0-9]*}}] (%{{.*}}[0, 0] [64, 20] [32, 1])

module {
  air.channel @chan [1, 4]
  func.func @n_slices(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 128, 500, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c96 = arith.constant 96 : index
      %c128 = arith.constant 128 : index
      %c500 = arith.constant 500 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      %n1 = arith.addi %offset_n, %c32 : index
      %n2 = arith.addi %offset_n, %c64 : index
      %n3 = arith.addi %offset_n, %c96 : index
      %g0 = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c32] [%c500, %c1_0]) : (memref<*xf32>)
      %g1 = air.channel.get async @chan[%c0_0, %c1_0] (%arg7[%offset_m, %n1] [%c64, %c32] [%c500, %c1_0]) : (memref<*xf32>)
      %g2 = air.channel.get async @chan[%c0_0, %c2_0] (%arg7[%offset_m, %n2] [%c64, %c32] [%c500, %c1_0]) : (memref<*xf32>)
      %g3 = air.channel.get async @chan[%c0_0, %c3_0] (%arg7[%offset_m, %n3] [%c64, %c32] [%c500, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %b0 = memref.alloc() : memref<64x32xf32, 1>
        %b1 = memref.alloc() : memref<64x32xf32, 1>
        %b2 = memref.alloc() : memref<64x32xf32, 1>
        %b3 = memref.alloc() : memref<64x32xf32, 1>
        %p0 = air.channel.put async @chan[%c0_s, %c0_s] (%b0[] [] []) : (memref<64x32xf32, 1>)
        %p1 = air.channel.put async @chan[%c0_s, %c1_s] (%b1[] [] []) : (memref<64x32xf32, 1>)
        %p2 = air.channel.put async @chan[%c0_s, %c2_s] (%b2[] [] []) : (memref<64x32xf32, 1>)
        %p3 = air.channel.put async @chan[%c0_s, %c3_s] (%b3[] [] []) : (memref<64x32xf32, 1>)
      }
    }
    return
  }
}

// -----

// The L2 put sends the tile out of a larger buffer, with its own offsets,
// sizes and strides. M=100: the last M tile has 36 rows. Only the put's
// sizes change.

// CHECK-LABEL: func.func @put_with_sizes
// CHECK: air.launch
// CHECK: air.launch
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [36, 128] [%c512{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: air.segment
// CHECK: channel.put {{.*}} @chan_m_boundary[{{.*}}] (%{{.*}}[%c0{{[_0-9]*}}, %c64{{[_0-9]*}}] [36, 128] [%c256{{[_0-9]*}}, %c1{{[_0-9]*}}])

module {
  air.channel @chan [1, 1]
  func.func @put_with_sizes(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c64_s = arith.constant 64 : index
        %c128_s = arith.constant 128 : index
        %c256_s = arith.constant 256 : index
        %b = memref.alloc() : memref<64x256xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[%c0_s, %c64_s] [%c64_s, %c128_s] [%c256_s, %c1_s]) : (memref<64x256xf32, 1>)
      }
    }
    return
  }
}

// -----

// A square tile (64x64): the block's sizes fit either order. N is the
// dimension with unit stride in L3, here the second. M=100: 36 rows.

// CHECK-LABEL: func.func @square_row_major
// CHECK: air.launch
// CHECK: air.launch
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [36, 64] [%c128{{[_0-9]*}}, %c1{{[_0-9]*}}])
// CHECK: channel.put {{.*}} @chan_m_boundary[{{.*}}] (%{{.*}}[0, 0] [36, 64] [64, 1])

module {
  air.channel @chan [1, 1]
  func.func @square_row_major(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c2, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 128, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c64 : index
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c64] [%c128, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<64x64xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[] [] []) : (memref<64x64xf32, 1>)
      }
    }
    return
  }
}

// -----

// The same square tile, the block's first dimension the one with unit
// stride in L3: that one is N, and M is the second. M=100: 36 columns of
// the block.

// CHECK-LABEL: func.func @square_unit_stride_first
// CHECK: air.launch
// CHECK: air.launch
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [64, 36] [%c1{{[_0-9]*}}, %c128{{[_0-9]*}}])
// CHECK: channel.put {{.*}} @chan_m_boundary[{{.*}}] (%{{.*}}[0, 0] [64, 36] [64, 1])

module {
  air.channel @chan [1, 1]
  func.func @square_unit_stride_first(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c2, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 128, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c64 : index
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_n, %offset_m] [%c64, %c64] [%c1_0, %c128]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<64x64xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[] [] []) : (memref<64x64xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: the block's sizes are not constant.

// CHECK-LABEL: func.func @dynamic_sizes
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%{{.*}}, %c128{{[_0-9]*}}]

module {
  air.channel @chan [1, 1]
  func.func @dynamic_sizes(%arg0: memref<*xf32>, %rows: index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0, %arg8=%rows) : memref<*xf32>, index attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      // expected-warning@+1 {{output transfer is not a constant 2-D block; not clipped}}
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%arg8, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<64x128xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[] [] []) : (memref<64x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: a 48x128 block is neither the 64x128 tile nor one of its
// slices.

// CHECK-LABEL: func.func @unknown_block
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c48{{[_0-9]*}}, %c128{{[_0-9]*}}]

module {
  air.channel @chan [1, 1]
  func.func @unknown_block(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c48 = arith.constant 48 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      // expected-warning@+1 {{output block 48x128 matches neither 64x128 nor a shim's part of it; not clipped}}
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c48, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<48x128xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[] [] []) : (memref<48x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: the L2 put sends a different block than the get receives.

// CHECK-LABEL: func.func @put_sends_other_block
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]

module {
  air.channel @chan [1, 1]
  func.func @put_sends_other_block(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      // expected-warning@+1 {{no L2 put that sends this output block whole; not clipped}}
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c128_s = arith.constant 128 : index
        %c8192_s = arith.constant 8192 : index
        %b = memref.alloc() : memref<64x128xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[%c0_s] [%c8192_s] [%c1_s]) : (memref<64x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// The channel indices number the shims in the opposite order to their
// rows: index 3 carries rows 0-63, index 0 rows 192-255. A slice's place is
// read from its offset, not its index. M=440: in the last M tile, rows
// 192-255 are past the output (index 0 is removed) and rows 128-183 are the
// last 56 (index 1 is clipped).

// CHECK-LABEL: func.func @indices_reversed
// CHECK: air.launch
// CHECK: air.launch
// CHECK-NOT: @chan_m_boundary[%c0
// CHECK: channel.get {{.*}} @chan_m_boundary[%c3{{[_0-9]*}}, {{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_m_boundary[%c2{{[_0-9]*}}, {{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_m_boundary[%c1{{[_0-9]*}}, {{.*}}] ({{.*}} [56, 128]
// CHECK-NOT: @chan_m_boundary[%c0
// CHECK: air.segment
// CHECK-NOT: @chan_m_boundary[%c0
// CHECK: channel.put {{.*}} @chan_m_boundary[%c1{{[_0-9]*}}, {{.*}}] (%{{.*}}[0, 0] [56, 128] [128, 1])

module {
  air.channel @chan [4, 1]
  func.func @indices_reversed(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 440, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2_0 = arith.constant 2 : index
      %c3_0 = arith.constant 3 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c192 = arith.constant 192 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c256 : index
      %offset_n = arith.muli %arg2, %c128 : index
      %m1 = arith.addi %offset_m, %c64 : index
      %m2 = arith.addi %offset_m, %c128 : index
      %m3 = arith.addi %offset_m, %c192 : index
      %g3 = air.channel.get async @chan[%c3_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      %g2 = air.channel.get async @chan[%c2_0, %c0_0] (%arg7[%m1, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      %g1 = air.channel.get async @chan[%c1_0, %c0_0] (%arg7[%m2, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      %g0 = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%m3, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c2_s = arith.constant 2 : index
        %c3_s = arith.constant 3 : index
        %b0 = memref.alloc() : memref<64x128xf32, 1>
        %b1 = memref.alloc() : memref<64x128xf32, 1>
        %b2 = memref.alloc() : memref<64x128xf32, 1>
        %b3 = memref.alloc() : memref<64x128xf32, 1>
        %p0 = air.channel.put async @chan[%c0_s, %c0_s] (%b0[] [] []) : (memref<64x128xf32, 1>)
        %p1 = air.channel.put async @chan[%c1_s, %c0_s] (%b1[] [] []) : (memref<64x128xf32, 1>)
        %p2 = air.channel.put async @chan[%c2_s, %c0_s] (%b2[] [] []) : (memref<64x128xf32, 1>)
        %p3 = air.channel.put async @chan[%c3_s, %c0_s] (%b3[] [] []) : (memref<64x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// A removed shim whose transfers are synchronous but wait on a token: a
// blocking wait_all on that token takes each one's place. M=192 with
// 128-row tiles: the last M tile has 64 rows, all in shim 0.

// CHECK-LABEL: func.func @sync_dropped_shim
// CHECK: air.launch
// CHECK: air.launch
// CHECK: %[[T:.*]] = air.wait_all async
// CHECK-NOT: @chan_m_boundary[%c1
// CHECK: air.wait_all [%[[T]]]
// CHECK: air.segment
// CHECK: %[[TS:.*]] = air.wait_all async
// CHECK-NOT: @chan_m_boundary[%c1
// CHECK: air.wait_all [%[[TS]]]

module {
  air.channel @chan [2, 1]
  func.func @sync_dropped_shim(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 192, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c128 : index
      %offset_n = arith.muli %arg2, %c128 : index
      %m1 = arith.addi %offset_m, %c64 : index
      %t = air.wait_all async
      air.channel.get [%t] @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.channel.get [%t] @chan[%c1_0, %c0_0] (%arg7[%m1, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %ts = air.wait_all async
        %b0 = memref.alloc() : memref<64x128xf32, 1>
        %b1 = memref.alloc() : memref<64x128xf32, 1>
        air.channel.put [%ts] @chan[%c0_s, %c0_s] (%b0[] [] []) : (memref<64x128xf32, 1>)
        air.channel.put [%ts] @chan[%c1_s, %c0_s] (%b1[] [] []) : (memref<64x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: the two slices' offsets have different bases, so their
// places in the tile cannot be told.

// CHECK-LABEL: func.func @slices_different_bases
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c32{{[_0-9]*}}, %c128{{[_0-9]*}}]
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c32{{[_0-9]*}}, %c128{{[_0-9]*}}]

module {
  air.channel @chan [2, 1]
  func.func @slices_different_bases(%arg0: memref<*xf32>, %row: index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0, %arg8=%row) : memref<*xf32>, index attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      // expected-warning@+1 {{cannot tell which slice of the tile this output transfer moves; not clipped}}
      %g0 = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c32, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      // expected-warning@+1 {{cannot tell which slice of the tile this output transfer moves; not clipped}}
      %g1 = air.channel.get async @chan[%c1_0, %c0_0] (%arg7[%arg8, %offset_n] [%c32, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %b0 = memref.alloc() : memref<32x128xf32, 1>
        %b1 = memref.alloc() : memref<32x128xf32, 1>
        %p0 = air.channel.put async @chan[%c0_s, %c0_s] (%b0[] [] []) : (memref<32x128xf32, 1>)
        %p1 = air.channel.put async @chan[%c1_s, %c0_s] (%b1[] [] []) : (memref<32x128xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: a square block with no unit stride in L3, so neither
// dimension can be taken as N.

// CHECK-LABEL: func.func @square_no_unit_stride
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c64{{[_0-9]*}}] [%c256{{[_0-9]*}}, %c2{{[_0-9]*}}]

module {
  air.channel @chan [1, 1]
  func.func @square_no_unit_stride(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c2, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 128, 1>} {
      %c0_0 = arith.constant 0 : index
      %c2_0 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c256 = arith.constant 256 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c64 : index
      // expected-warning@+1 {{square output block without exactly one unit-stride dimension; not clipped}}
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c64] [%c256, %c2_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<64x64xf32, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%b[] [] []) : (memref<64x64xf32, 1>)
      }
    }
    return
  }
}

// -----

// Not clipped: the L2 put sends a strided view whole, and clipping it would
// need its layout.

// CHECK-LABEL: func.func @strided_l2
// CHECK: channel.get {{.*}} @chan_m_boundary[{{.*}}] ({{.*}} [%c64{{[_0-9]*}}, %c128{{[_0-9]*}}]

module {
  air.channel @chan [1, 1]
  func.func @strided_l2(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    air.launch (%arg1, %arg2, %arg3) in (%arg4=%c2, %arg5=%c4, %arg6=%c1) args(%arg7=%arg0) : memref<*xf32> attributes {air.actual_sizes = array<i64: 100, 512, 1>} {
      %c0_0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c512 = arith.constant 512 : index
      %offset_m = arith.muli %arg1, %c64 : index
      %offset_n = arith.muli %arg2, %c128 : index
      // expected-warning@+1 {{no L2 put that sends this output block whole; not clipped}}
      %g = air.channel.get async @chan[%c0_0, %c0_0] (%arg7[%offset_m, %offset_n] [%c64, %c128] [%c512, %c1_0]) : (memref<*xf32>)
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %b = memref.alloc() : memref<64x256xf32, 1>
        %v = memref.subview %b[0, 0] [64, 128] [1, 1] : memref<64x256xf32, 1> to memref<64x128xf32, strided<[256, 1]>, 1>
        %p = air.channel.put async @chan[%c0_s, %c0_s] (%v[] [] []) : (memref<64x128xf32, strided<[256, 1]>, 1>)
      }
    }
    return
  }
}
