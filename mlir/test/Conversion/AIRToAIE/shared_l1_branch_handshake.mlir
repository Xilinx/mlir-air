//===- shared_l1_branch_handshake.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s

// A polling handshake (Qwen4's decode issuer / receiver): in a bounded loop,
// while its word 0 is not yet the one awaited, the receiver takes a value
// into its own buffer and passes it on through the shared buffer, and the
// issuer counts its tries and reads the value back from there. Both access the shared buffer once a
// taken branch: the locks go around the accesses, inside the branches. Held
// from the top of the loop body instead, the receiver would keep the buffer
// while it waits for what the issuer sends only after it has the buffer.

// CHECK-DAG: %[[R:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[R]])
// CHECK: scf.for
// CHECK-NOT: aie.use_lock(%{{.*}}shared
// CHECK: scf.if
// CHECK: aie.use_lock(%[[S:.*]]_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: vector.transfer_write
// CHECK-NEXT: aie.use_lock(%[[S]]_cons_lock, Release

module {
  func.func @handshake(%arg0: i32) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%lb=%arg0) : i32 {
      air.segment @s args(%lb2=%lb) : i32 {
        %c1_0 = arith.constant 1 : index
        %seen = memref.alloc() : memref<16xi32, 2>
        air.herd @issuer tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%sh=%seen, %l=%lb2) : memref<16xi32, 2>, i32 attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c0_i = arith.constant 0 : i32
          %c1_i = arith.constant 1 : i32
          %c64_i = arith.constant 64 : i32
          %cmd = memref.alloc() : memref<16xi32, 2>
          scf.for %i = %c0_i to %c64_i step %c1_i : i32 {
            %w = memref.load %cmd[%c0] : memref<16xi32, 2>
            %go = arith.cmpi slt, %w, %l : i32
            scf.if %go {
              %one = arith.constant 1 : index
              %n = arith.addi %w, %c1_i : i32
              memref.store %n, %cmd[%one] : memref<16xi32, 2>
              %r = vector.transfer_read %sh[%c0], %c0_i {in_bounds = [true]} : memref<16xi32, 2>, vector<16xi32>
              vector.transfer_write %r, %cmd[%c0] {in_bounds = [true]} : vector<16xi32>, memref<16xi32, 2>
            }
          }
        }
        air.herd @receiver tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%sh=%seen, %l=%lb2) : memref<16xi32, 2>, i32 attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c0_i = arith.constant 0 : i32
          %c1_i = arith.constant 1 : i32
          %c64_i = arith.constant 64 : i32
          %cmd = memref.alloc() : memref<16xi32, 2>
          scf.for %i = %c0_i to %c64_i step %c1_i : i32 {
            %w = memref.load %cmd[%c0] : memref<16xi32, 2>
            %go = arith.cmpi slt, %w, %l : i32
            scf.if %go {
              %r = vector.transfer_read %cmd[%c0], %c0_i {in_bounds = [true]} : memref<16xi32, 2>, vector<16xi32>
              vector.transfer_write %r, %sh[%c0] {in_bounds = [true]} : vector<16xi32>, memref<16xi32, 2>
            }
          }
        }
      }
    }
    return
  }
}
