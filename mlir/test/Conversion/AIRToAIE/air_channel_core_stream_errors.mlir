//===- air_channel_core_stream_errors.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-to-aie="row-offset=2 col-offset=0 device=npu3"

// Core stream ends that air-to-aie cannot lower.

// Two channels pinned to one stream port of a core.
module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream", core_port = 0}
  air.channel @b [1, 1] {channel_type = "npu_core_stream", core_port = 0}
  func.func private @k(!air.stream, !air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @a[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.channel.put @b[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %s0 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          // expected-error @+1 {{core_port 0 of tile (0, 2) is taken by another channel}}
          %s1 = air.channel.stream_get @b[%tx, %ty] : !air.stream
          func.call @k(%s0, %s1) : (!air.stream, !air.stream) -> ()
        }
      }
    }
    return
  }
}

// -----

// More channels into a core than it has input stream ports: the third finds
// none free.
module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream"}
  air.channel @b [1, 1] {channel_type = "npu_core_stream"}
  air.channel @c [1, 1] {channel_type = "npu_core_stream"}
  air.channel @d [1, 1] {channel_type = "npu_core_stream"}
  func.func private @k(!air.stream, !air.stream, !air.stream, !air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @a[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.channel.put @b[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.channel.put @c[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.channel.put @d[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %s0 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          %s1 = air.channel.stream_get @b[%tx, %ty] : !air.stream
          // expected-error @+1 {{no free core input stream port on tile (0, 2), which has 2}}
          %s2 = air.channel.stream_get @c[%tx, %ty] : !air.stream
          %s3 = air.channel.stream_get @d[%tx, %ty] : !air.stream
          func.call @k(%s0, %s1, %s2, %s3) : (!air.stream, !air.stream, !air.stream, !air.stream) -> ()
        }
      }
    }
    return
  }
}

// -----

// A stream handle used by anything but a kernel call.
module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream"}
  func.func private @k(!air.stream)
  func.func private @port(i32)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @a[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          %s0 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          // expected-error @+1 {{takes a core stream handle; only a kernel call can}}
          %x = builtin.unrealized_conversion_cast %s0 : !air.stream to i32
          func.call @port(%x) : (i32) -> ()
        }
      }
    }
    return
  }
}

// -----

// A pinned port the core does not have.
module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream", core_port = 2}
  func.func private @k(!air.stream)
  func.func @f(%a: memref<1024xi32>) {
    air.launch () in () args(%arg = %a) : memref<1024xi32> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      air.channel.put @a[%c0, %c0] (%arg[%c0] [%c1024] [%c1]) : (memref<1024xi32>)
      air.segment @seg {
        %h1 = arith.constant 1 : index
        air.herd @h tile (%tx, %ty) in (%sx = %h1, %sy = %h1) {
          // expected-error @+1 {{core_port 2 is not a core input stream port of tile (0, 2), whose ports are 0 to 1}}
          %s0 = air.channel.stream_get @a[%tx, %ty] : !air.stream
          func.call @k(%s0) : (!air.stream) -> ()
        }
      }
    }
    return
  }
}
