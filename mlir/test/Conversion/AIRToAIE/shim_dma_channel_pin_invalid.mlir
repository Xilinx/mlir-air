//===- shim_dma_channel_pin_invalid.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu1_1col' -verify-diagnostics -split-input-file

// air.shim_dma_channel errors, on shim_pkt_pinned_channel.mlir's design.

// A channel past the shim's MM2S channels.
module {
  air.channel @pkt_in_0 [1, 1] {air.shim_dma_channel = 7 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_1 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_2 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out [1, 1]
  func.func @func_pkt_pinned(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.channel.put @pkt_in_1[] (%arg1[] [] []) {id = 2 : i32} : (memref<64xi32>)
    // expected-error @+1 {{air.shim_dma_channel = 7 is out of range [0, 2)}}
    air.channel.put @pkt_in_0[] (%arg0[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.channel.put @pkt_in_2[] (%arg2[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      %l2_1 = memref.alloc() : memref<64xi32, 1>
      %l2_2 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 4 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 5 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_2[] (%l2_2[] [] []) {id = 6 : i32} : (memref<64xi32, 1>)
      air.channel.put @to_core[] (%l2_0[] [] []) {id = 7 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        %res = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%buf[] [] []) {id = 8 : i32} : (memref<64xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%res[] [] []) {id = 9 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
        memref.dealloc %res : memref<64xi32, 2>
      }
      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) {id = 10 : i32} : (memref<64xi32, 1>)
      air.channel.put @out[] (%l2_out[] [] []) {id = 11 : i32} : (memref<64xi32, 1>)
      memref.dealloc %l2_0 : memref<64xi32, 1>
      memref.dealloc %l2_1 : memref<64xi32, 1>
      memref.dealloc %l2_2 : memref<64xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    air.channel.get @out[] (%arg3[] [] []) {id = 12 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// A per-index list whose length is not the bundle's.
module {
  air.channel @pkt_in_0 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_1 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_2 [1, 1] {channel_type = "npu_dma_packet"}
  // expected-error @+1 {{air.shim_dma_channel has 1 entries for a bundle of 2}}
  air.channel @bun [2, 1] {air.shim_dma_channel = [1], channel_type = "npu_dma_packet"}
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out [1, 1]
  func.func @func_pkt_pinned(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.channel.put @pkt_in_1[] (%arg1[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.channel.put @pkt_in_0[] (%arg0[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.channel.put @pkt_in_2[] (%arg2[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.channel.put @bun[%c0, %c0] (%arg2[] [] []) {id = 13 : i32} : (memref<64xi32>)
    air.channel.put @bun[%c1, %c0] (%arg2[] [] []) {id = 14 : i32} : (memref<64xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      %l2_1 = memref.alloc() : memref<64xi32, 1>
      %l2_2 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 4 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 5 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_2[] (%l2_2[] [] []) {id = 6 : i32} : (memref<64xi32, 1>)
      %c0_b = arith.constant 0 : index
      %l2_b0 = memref.alloc() : memref<64xi32, 1>
      %l2_b1 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @bun[%c0_b, %c0_b] (%l2_b0[] [] []) {id = 15 : i32} : (memref<64xi32, 1>)
      air.channel.get @bun[%c1_0, %c0_b] (%l2_b1[] [] []) {id = 16 : i32} : (memref<64xi32, 1>)
      air.channel.put @to_core[] (%l2_0[] [] []) {id = 7 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        %res = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%buf[] [] []) {id = 8 : i32} : (memref<64xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%res[] [] []) {id = 9 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
        memref.dealloc %res : memref<64xi32, 2>
      }
      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) {id = 10 : i32} : (memref<64xi32, 1>)
      air.channel.put @out[] (%l2_out[] [] []) {id = 11 : i32} : (memref<64xi32, 1>)
      memref.dealloc %l2_0 : memref<64xi32, 1>
      memref.dealloc %l2_1 : memref<64xi32, 1>
      memref.dealloc %l2_2 : memref<64xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    air.channel.get @out[] (%arg3[] [] []) {id = 12 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// A circuit flow pinned to the channel two packet flows share.
module {
  air.channel @pkt_in_0 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_1 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_2 [1, 1] {air.shim_dma_channel = 1 : i32}
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out [1, 1]
  func.func @func_pkt_pinned(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.channel.put @pkt_in_1[] (%arg1[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.channel.put @pkt_in_0[] (%arg0[] [] []) {id = 1 : i32} : (memref<64xi32>)
    // expected-error @+1 {{air.shim_dma_channel = 1 is already used by a flow it cannot share with (both must be pinned packet flows)}}
    air.channel.put @pkt_in_2[] (%arg2[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      %l2_1 = memref.alloc() : memref<64xi32, 1>
      %l2_2 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 4 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 5 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_2[] (%l2_2[] [] []) {id = 6 : i32} : (memref<64xi32, 1>)
      air.channel.put @to_core[] (%l2_0[] [] []) {id = 7 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        %res = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%buf[] [] []) {id = 8 : i32} : (memref<64xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%res[] [] []) {id = 9 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
        memref.dealloc %res : memref<64xi32, 2>
      }
      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) {id = 10 : i32} : (memref<64xi32, 1>)
      air.channel.put @out[] (%l2_out[] [] []) {id = 11 : i32} : (memref<64xi32, 1>)
      memref.dealloc %l2_0 : memref<64xi32, 1>
      memref.dealloc %l2_1 : memref<64xi32, 1>
      memref.dealloc %l2_2 : memref<64xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    air.channel.get @out[] (%arg3[] [] []) {id = 12 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// The same, with the circuit flow allocated first: the packet flow may not
// join it either.
module {
  air.channel @pkt_in_0 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_1 [1, 1] {air.shim_dma_channel = 1 : i32, channel_type = "npu_dma_packet"}
  air.channel @pkt_in_2 [1, 1] {air.shim_dma_channel = 1 : i32}
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out [1, 1]
  func.func @func_pkt_pinned(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    air.channel.put @pkt_in_2[] (%arg2[] [] []) {id = 3 : i32} : (memref<64xi32>)
    // expected-error @+1 {{air.shim_dma_channel = 1 is already used by a flow it cannot share with (both must be pinned packet flows)}}
    air.channel.put @pkt_in_1[] (%arg1[] [] []) {id = 2 : i32} : (memref<64xi32>)
    air.channel.put @pkt_in_0[] (%arg0[] [] []) {id = 1 : i32} : (memref<64xi32>)
    air.segment @seg0 {
      %c1_0 = arith.constant 1 : index
      %l2_0 = memref.alloc() : memref<64xi32, 1>
      %l2_1 = memref.alloc() : memref<64xi32, 1>
      %l2_2 = memref.alloc() : memref<64xi32, 1>
      air.channel.get @pkt_in_0[] (%l2_0[] [] []) {id = 4 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_1[] (%l2_1[] [] []) {id = 5 : i32} : (memref<64xi32, 1>)
      air.channel.get @pkt_in_2[] (%l2_2[] [] []) {id = 6 : i32} : (memref<64xi32, 1>)
      air.channel.put @to_core[] (%l2_0[] [] []) {id = 7 : i32} : (memref<64xi32, 1>)
      air.herd tile(%tx, %ty) in (%sx = %c1_0, %sy = %c1_0) attributes {sym_name = "herd0"} {
        %buf = memref.alloc() : memref<64xi32, 2>
        %res = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%buf[] [] []) {id = 8 : i32} : (memref<64xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%res[] [] []) {id = 9 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
        memref.dealloc %res : memref<64xi32, 2>
      }
      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) {id = 10 : i32} : (memref<64xi32, 1>)
      air.channel.put @out[] (%l2_out[] [] []) {id = 11 : i32} : (memref<64xi32, 1>)
      memref.dealloc %l2_0 : memref<64xi32, 1>
      memref.dealloc %l2_1 : memref<64xi32, 1>
      memref.dealloc %l2_2 : memref<64xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    air.channel.get @out[] (%arg3[] [] []) {id = 12 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// A negative channel.
module {
  air.channel @out0 [] {air.shim_dma_channel = -2 : i32, channel_type = "npu_dma_packet"}
  air.channel @out1 [] {channel_type = "npu_dma_packet"}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    air.segment @seg {
      %c1 = arith.constant 1 : index
      air.herd @h0 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out0[] (%buf[] [] []) {id = 1 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
      air.herd @h1 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out1[] (%buf[] [] []) {id = 2 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
    }
    // expected-error @+1 {{air.shim_dma_channel = -2 is out of range [0, 2)}}
    air.channel.get @out0[] (%arg0[] [] []) {id = 3 : i32} : (memref<64xi32>)
    air.channel.get @out1[] (%arg1[] [] []) {id = 4 : i32} : (memref<64xi32>)
    return
  }
}

// -----

// Two independent readbacks pinned to one channel: they would share one
// receive queue, and the producers need not arrive in the order of the host's
// BDs.
module {
  air.channel @out0 [] {air.shim_dma_channel = 0 : i32, channel_type = "npu_dma_packet"}
  air.channel @out1 [] {air.shim_dma_channel = 0 : i32, channel_type = "npu_dma_packet"}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    air.segment @seg {
      %c1 = arith.constant 1 : index
      air.herd @h0 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out0[] (%buf[] [] []) {id = 1 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
      air.herd @h1 tile(%tx, %ty) in (%sx = %c1, %sy = %c1)
          attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
        %buf = memref.alloc() : memref<64xi32, 2>
        air.channel.put @out1[] (%buf[] [] []) {id = 2 : i32} : (memref<64xi32, 2>)
        memref.dealloc %buf : memref<64xi32, 2>
      }
    }
    air.channel.get @out0[] (%arg0[] [] []) {id = 3 : i32} : (memref<64xi32>)
    // expected-error @+1 {{air.shim_dma_channel = 0 is already used by a readback of another channel; independent readbacks cannot share a shim channel}}
    air.channel.get @out1[] (%arg1[] [] []) {id = 4 : i32} : (memref<64xi32>)
    return
  }
}
