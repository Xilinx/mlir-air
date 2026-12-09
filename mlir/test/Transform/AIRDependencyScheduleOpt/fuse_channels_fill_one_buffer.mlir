//===- fuse_channels_fill_one_buffer.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -split-input-file | FileCheck %s

// A core's three passes over a row read its blocks into one L1 buffer, the
// third pass beside a parameter's blocks into another. The row's channels
// must be one (two channels filling one buffer would each take it when their
// own locks let them, out of the core's order): concatenated. The parameter's
// joins them too: the core takes it in only one of its passes, so the
// memtile's end is rebuilt in the core's order, the third pass's loop sending
// a row block and then a parameter block. The first two passes are served
// alike: one loop of the row's blocks, twice.

// CHECK-LABEL: func.func @passes_one_buffer
// CHECK: air.segment
// CHECK: scf.for %{{.*}} = %c0 to %c2 step
// CHECK-NEXT: scf.for
// CHECK-NEXT: air.channel.put{{.*}}@channel_0[] (%[[ROW:[a-z0-9_]+]][
// CHECK-NOT: air.channel.put
// CHECK: scf.for
// CHECK-NEXT: air.channel.put{{.*}}@channel_0[] (%[[ROW]][
// CHECK-NEXT: air.channel.put{{.*}}@channel_0[] (%[[PAR:[a-z0-9_]+]][
// CHECK: air.herd
// CHECK: scf.for
// CHECK-NEXT: air.channel.get{{.*}}@channel_0
// CHECK: scf.for
// CHECK-NEXT: air.channel.get{{.*}}@channel_0
// CHECK: scf.for
// CHECK-NEXT: air.channel.get{{.*}}@channel_0
// CHECK-NEXT: air.channel.get{{.*}}@channel_0

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  air.channel @channel_3 [1, 1]
  func.func @passes_one_buffer() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %tx, %row = air.execute -> (memref<1024xf32, 1>) {
          %al = memref.alloc() : memref<1024xf32, 1>
          air.execute_terminator %al : memref<1024xf32, 1>
        }
        %tw, %par = air.execute -> (memref<1024xf32, 1>) {
          %al = memref.alloc() : memref<1024xf32, 1>
          air.execute_terminator %al : memref<1024xf32, 1>
        }
        %2 = scf.for %i = %c0 to %c1024 step %c256 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @channel_0[] (%row[%i] [%c256] [%c1_s]) : (memref<1024xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %3 = scf.for %i = %c0 to %c1024 step %c256 iter_args(%t = %2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @channel_1[] (%row[%i] [%c256] [%c1_s]) : (memref<1024xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %4 = scf.for %i = %c0 to %c1024 step %c256 iter_args(%t = %3) -> (!air.async.token) {
          %p = air.channel.put async [%t] @channel_2[] (%row[%i] [%c256] [%c1_s]) : (memref<1024xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %5 = scf.for %i = %c0 to %c1024 step %c256 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @channel_3[] (%par[%i] [%c256] [%c1_s]) : (memref<1024xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %6 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c1024_h = arith.constant 1024 : index
          %tb, %buf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %tp, %pbuf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %7 = scf.for %i = %c0_h to %c1024_h step %c256_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_0[%x, %y] (%buf[] [] []) : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %8 = scf.for %i = %c0_h to %c1024_h step %c256_h iter_args(%t = %7) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_1[%x, %y] (%buf[] [] []) : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %9 = scf.for %i = %c0_h to %c1024_h step %c256_h iter_args(%t = %8) -> (!air.async.token) {
            %g = air.channel.get async [%t] @channel_2[%x, %y] (%buf[] [] []) : (memref<256xf32, 2>)
            %h = air.channel.get async [%t] @channel_3[%x, %y] (%pbuf[] [] []) : (memref<256xf32, 2>)
            %w = air.wait_all async [%g, %h]
            scf.yield %w : !air.async.token
          }
          %td = air.execute [%9] {
            memref.dealloc %buf : memref<256xf32, 2>
            memref.dealloc %pbuf : memref<256xf32, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// A core reads blocks in one loop and sends results in the next: the two
// channels move data opposite ways and stay two, though the loops are one
// after the other.

// CHECK-LABEL: func.func @in_then_out
// CHECK: air.herd
// CHECK: air.channel.get{{.*}}@chan_in
// CHECK: air.channel.put{{.*}}@chan_out

module {
  air.channel @chan_in [1, 1]
  air.channel @chan_out [1, 1]
  func.func @in_then_out() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %tx, %l2 = air.execute -> (memref<256xf32, 1>) {
          %al = memref.alloc() : memref<256xf32, 1>
          air.execute_terminator %al : memref<256xf32, 1>
        }
        %2 = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chan_in[] (%l2[] [] []) : (memref<256xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %3 = scf.for %i = %c0 to %c4 step %c1_s iter_args(%t = %2) -> (!air.async.token) {
          %g = air.channel.get async [%t] @chan_out[] (%l2[] [] []) : (memref<256xf32, 1>)
          scf.yield %g : !air.async.token
        }
        %4 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %tb, %buf = air.execute -> (memref<256xf32, 2>) {
            %al = memref.alloc() : memref<256xf32, 2>
            air.execute_terminator %al : memref<256xf32, 2>
          }
          %5 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %tb) -> (!air.async.token) {
            %g = air.channel.get async [%t] @chan_in[%x, %y] (%buf[] [] []) : (memref<256xf32, 2>)
            scf.yield %g : !air.async.token
          }
          %6 = scf.for %i = %c0_h to %c4_h step %c1_h iter_args(%t = %5) -> (!air.async.token) {
            %p = air.channel.put async [%t] @chan_out[%x, %y] (%buf[] [] []) : (memref<256xf32, 2>)
            scf.yield %p : !air.async.token
          }
          %td = air.execute [%6] {
            memref.dealloc %buf : memref<256xf32, 2>
          }
        }
      }
    }
    return
  }
}
