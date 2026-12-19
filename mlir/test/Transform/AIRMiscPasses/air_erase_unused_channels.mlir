//===- air_erase_unused_channels.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// air-erase-unused-channels erases the same declarations as the air.channel
// canonicalization pattern: those no put or get names.

// RUN: air-opt %s -air-erase-unused-channels | FileCheck %s
// RUN: air-opt %s -canonicalize | FileCheck %s --check-prefix=CANON
// RUN: air-opt %s -canonicalize="disable-patterns=FoldUnusedChannel" | FileCheck %s --check-prefix=NOFOLD

// CHECK-NOT: air.channel @unused
// CHECK: air.channel @put_only
// CHECK: air.channel @get_only
// CHECK-NOT: air.channel @unused

// CANON-NOT: air.channel @unused
// CANON: air.channel @put_only
// CANON: air.channel @get_only

// NOFOLD: air.channel @unused
// NOFOLD: air.channel @put_only
// NOFOLD: air.channel @get_only
// NOFOLD: air.channel @unused_too

module {
  air.channel @unused [1, 1]
  air.channel @put_only [1, 1]
  air.channel @get_only [1, 1]
  air.channel @unused_too [1, 1]
  func.func @f(%arg0: memref<16xi32>) {
    air.channel.put @put_only[] (%arg0[] [] []) : (memref<16xi32>)
    air.channel.get @get_only[] (%arg0[] [] []) : (memref<16xi32>)
    return
  }
}
