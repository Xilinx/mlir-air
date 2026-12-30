//===- token_deps.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// A synchronous acquire or release that names dependencies keeps them when it
// becomes async (D90): the acquire waits for %w, and the release for it
// through the acquire (the direct edge is implied, and pruned).
// CHECK-LABEL: func.func @deps
// CHECK: %[[W:.*]] = air.wait_all async
// CHECK: %[[A:.*]] = air.token.acquire async [%[[W]]] %{{.*}}
// CHECK: air.token.release async [%[[A]]] %{{.*}}
module {
  func.func @deps() {
    air.launch () in () {
      air.segment @s {
        %c1 = arith.constant 1 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %t = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%b=%buf, %k=%t) : memref<16xi32, 2 : i32>, !air.token {
          %w = air.wait_all async
          air.token.acquire [%w] %k
          air.token.release [%w] %k
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
    }
    return
  }
}
