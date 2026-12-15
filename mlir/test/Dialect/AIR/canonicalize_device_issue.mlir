//===- canonicalize_device_issue.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -canonicalize | FileCheck %s

// Folding a whole-buffer pattern rebuilds the put; it keeps its pairing with
// the air.channel.issue that starts it.

// CHECK-LABEL: func.func @keep_pairing
// CHECK: air.channel.put @c[] (%{{.*}}[] [] []) {air.device_issue = 3 : i64}
air.channel @c []
func.func @keep_pairing() {
  %buf = memref.alloc() : memref<8x256xi32, 1 : i32>
  air.channel.put @c[] (%buf[0, 0] [8, 256] [256, 1]) {air.device_issue = 3 : i64} : (memref<8x256xi32, 1 : i32>)
  return
}

// So does the count of its starts the host waits for (0: uncounted). Without
// it the lowering takes the put for one started once a run: the core's
// second start waits for an arm the host never gives.

// CHECK-LABEL: func.func @keep_count
// CHECK: air.channel.put @c[] (%{{.*}}[] [] []) {air.device_issue = 4 : i64, air.device_issue_count = 0 : i64}
func.func @keep_count() {
  %buf = memref.alloc() : memref<1x16xi32>
  air.channel.put @c[] (%buf[0, 0] [1, 16] [16, 1]) {air.device_issue = 4 : i64, air.device_issue_count = 0 : i64} : (memref<1x16xi32>)
  return
}
