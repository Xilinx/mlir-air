//===- token_handoff.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// Two cores hand a buffer to each other with counting tokens (D90). An
// acquire or release orders everything before it against everything after
// it: the write waits for the acquire, the release for the write. The tokens
// are not events: no air.execute around them, no wait for the buffer's.

// CHECK-LABEL: func.func @handoff
// CHECK: %[[EXEC:.*]], %[[BUF:.*]] = air.execute -> (memref<16xi32, 2 : i32>)
// CHECK-NOT: air.wait_all [
// CHECK: %[[FULL:.*]] = air.token.alloc %[[BUF]] : memref<16xi32, 2 : i32>
// CHECK: %[[EMPTY:.*]] = air.token.alloc %[[BUF]] init(1) : memref<16xi32, 2 : i32>
// CHECK: air.herd @h async
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[A:.*]] = air.token.acquire async [%[[T]]] %{{.*}}
// CHECK: %[[W:.*]] = air.execute [%[[A]]] {
// CHECK-NEXT: func.call @produce
// CHECK: %[[R:.*]] = air.token.release async [%[[W]]] %{{.*}}
// CHECK: scf.for {{.*}} iter_args(%[[T2:.*]] = %{{.*}})
// CHECK: %[[A2:.*]] = air.token.acquire async [%[[T2]]] %{{.*}}
// CHECK: %[[C:.*]] = air.execute [%[[A2]]{{.*}}] {
// CHECK-NEXT: func.call @consume
// CHECK: air.token.release async [%[[C]]] %{{.*}}
module {
  func.func private @produce(memref<16xi32, 2 : i32>) attributes {link_with = "k.o"}
  func.func private @consume(memref<16xi32, 2 : i32>) attributes {link_with = "k.o"}
  func.func @handoff() {
    air.launch () in () {
      air.segment @s {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c2) args(%b=%buf, %f=%full, %e=%empty) : memref<16xi32, 2 : i32>, !air.token, !air.token {
          %z = arith.constant 0 : index
          %one = arith.constant 1 : index
          %two = arith.constant 2 : index
          %is_p = arith.cmpi eq, %ty, %z : index
          scf.if %is_p {
            scf.for %k = %z to %two step %one {
              air.token.acquire %e
              func.call @produce(%b) : (memref<16xi32, 2 : i32>) -> ()
              air.token.release %f
            }
          } else {
            scf.for %k = %z to %two step %one {
              air.token.acquire %f
              func.call @consume(%b) : (memref<16xi32, 2 : i32>) -> ()
              air.token.release %e
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
    }
    return
  }
}
