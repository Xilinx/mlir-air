//===- scf_for_branch_iter_arg.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// Async ops in the regions of branch ops in an scf.for body, nested or not,
// wait for the loop's token iter_arg, so each iteration's gets on one channel
// follow the previous iteration's: the get on @q also waits for a get before
// the loop, the get on @v for nothing else.

// CHECK-LABEL: func.func @branch_in_loop
// CHECK: air.herd
// CHECK: scf.for {{.*}} iter_args(%[[IT:[a-z0-9_]+]] =
// CHECK: air.channel.get async [{{.*}}%[[IT]]{{.*}}] @q
// CHECK: air.channel.get async [{{.*}}%[[IT]]{{.*}}] @v

// A loop in a branch in a loop, its get with nothing else to wait for: the
// inner loop starts after the outer loop's token.
// CHECK-LABEL: func.func @loop_in_branch_in_loop
// CHECK: air.herd
// CHECK: scf.for {{.*}} iter_args(%[[OUT:[a-z0-9_]+]] =
// CHECK: scf.if
// CHECK: %[[INIT:.*]] = air.wait_all async [%[[OUT]]]
// CHECK-NEXT: scf.for {{.*}} iter_args(%[[IN:[a-z0-9_]+]] = %[[INIT]])
// CHECK: air.channel.get async [%[[IN]]] @n

air.channel @q [1, 1]
air.channel @v [1, 1]
func.func @branch_in_loop(%src: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%s=%src) : memref<64xi32> {
    air.segment @seg args(%ss=%s) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %c0_s = arith.constant 0 : index
      %c3_s = arith.constant 3 : index
      %c2_s = arith.constant 2 : index
      scf.for %k = %c0_s to %c3_s step %c1_s {
        air.channel.put @q[] (%ss[] [] []) : (memref<64xi32>)
      }
      scf.for %k = %c0_s to %c2_s step %c1_s {
        air.channel.put @v[] (%ss[] [] []) : (memref<64xi32>)
      }
      air.herd @h tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %l1 = memref.alloc() : memref<64xi32, 2 : i32>
        %l2 = memref.alloc() : memref<64xi32, 2 : i32>
        %cond = arith.cmpi eq, %y, %c0 : index
        scf.if %cond {
          air.channel.get @q[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
        }
        scf.for %i = %c0 to %c2 step %c1_h {
          scf.if %cond {
            air.channel.get @q[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
          }
          scf.if %cond {
            %cx = arith.cmpi eq, %x, %c0 : index
            scf.if %cx {
              air.channel.get @v[%x, %y] (%l2[] [] []) : (memref<64xi32, 2 : i32>)
            }
          }
        }
        memref.dealloc %l1 : memref<64xi32, 2 : i32>
        memref.dealloc %l2 : memref<64xi32, 2 : i32>
      }
    }
  }
  return
}

air.channel @n [1, 1]
func.func @loop_in_branch_in_loop(%src: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  air.launch (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%s=%src) : memref<64xi32> {
    air.segment @seg args(%ss=%s) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %c0_s = arith.constant 0 : index
      %c4_s = arith.constant 4 : index
      scf.for %k = %c0_s to %c4_s step %c1_s {
        air.channel.put @n[] (%ss[] [] []) : (memref<64xi32>)
      }
      %buf = memref.alloc() : memref<64xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%l1=%buf) : memref<64xi32, 2 : i32> {
        %c0 = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %cond = arith.cmpi eq, %y, %c0 : index
        scf.for %i = %c0 to %c2 step %c1_h {
          scf.if %cond {
            scf.for %j = %c0 to %c2 step %c1_h {
              air.channel.get @n[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
            }
          }
        }
      }
      memref.dealloc %buf : memref<64xi32, 2 : i32>
    }
  }
  return
}
