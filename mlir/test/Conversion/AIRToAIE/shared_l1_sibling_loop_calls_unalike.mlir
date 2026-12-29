//===- shared_l1_sibling_loop_calls_unalike.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s

// shared_l1_sibling_loop_calls.mlir's pair, where the cores' runs would not
// come alike: the consumer's second loop runs twice as often (static trip
// counts 1, 1 against 1, 2), or the second loop's calls sit under branches
// whose constant conditions differ. Bracketed per run, one side would hand
// the buffer over more often than the other takes it; the locks stay around
// the outer loop, once per iteration on both sides.

// CHECK-LABEL: aie.device
// CHECK: aie.core
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock({{.*}}shared
// CHECK: aie.core
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock({{.*}}shared

// CHECK-LABEL: aie.device
// CHECK: aie.core
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock({{.*}}shared
// CHECK: aie.core
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock({{.*}}shared

module {
  func.func private @fill(memref<64xi8, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func private @take(memref<64xi8, 2>, memref<64xi8, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @pair(%arg0: i32, %arg1: i32) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%x=%arg0, %y=%arg1) : i32, i32 {
      air.segment @s args(%x2=%x, %y2=%y) : i32, i32 {
        %c1_0 = arith.constant 1 : index
        %h0 = memref.alloc() : memref<64xi8, 2>
        %h1 = memref.alloc() : memref<64xi8, 2>
        air.herd @c0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h0, %theirs=%h1, %n1=%x2, %n2=%y2) : memref<64xi8, 2>, memref<64xi8, 2>, i32, i32 attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %e1 = arith.index_cast %n1 : i32 to index
          %e2 = arith.index_cast %n2 : i32 to index
          %d = memref.alloc() : memref<64xi8, 2>
          scf.for %j = %c0 to %c4 step %c1_1 {
            scf.for %k = %c0 to %c1_1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %c1_1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
          }
        }
        air.herd @c1 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h1, %theirs=%h0, %n1=%x2, %n2=%y2) : memref<64xi8, 2>, memref<64xi8, 2>, i32, i32 attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c2 = arith.constant 2 : index
          %e1 = arith.index_cast %n1 : i32 to index
          %e2 = arith.index_cast %n2 : i32 to index
          %d = memref.alloc() : memref<64xi8, 2>
          scf.for %j = %c0 to %c4 step %c1_1 {
            scf.for %k = %c0 to %c1_1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %c2 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
          }
        }
      }
    }
    return
  }
}

// -----

module {
  func.func private @fill(memref<64xi8, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func private @take(memref<64xi8, 2>, memref<64xi8, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @pair(%arg0: i32, %arg1: i32) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%x=%arg0, %y=%arg1) : i32, i32 {
      air.segment @s args(%x2=%x, %y2=%y) : i32, i32 {
        %c1_0 = arith.constant 1 : index
        %h0 = memref.alloc() : memref<64xi8, 2>
        %h1 = memref.alloc() : memref<64xi8, 2>
        air.herd @c0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h0, %theirs=%h1, %n1=%x2, %n2=%y2) : memref<64xi8, 2>, memref<64xi8, 2>, i32, i32 attributes {x_loc = 0, y_loc = 2} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %b = arith.constant true

          %e1 = arith.index_cast %n1 : i32 to index
          %e2 = arith.index_cast %n2 : i32 to index
          %d = memref.alloc() : memref<64xi8, 2>
          scf.for %j = %c0 to %c4 step %c1_1 {
            scf.for %k = %c0 to %e1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %e2 step %c1_1 {
              scf.if %b {
                func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
                func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
              }
            }
          }
        }
        air.herd @c1 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h1, %theirs=%h0, %n1=%x2, %n2=%y2) : memref<64xi8, 2>, memref<64xi8, 2>, i32, i32 attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %b = arith.constant false

          %e1 = arith.index_cast %n1 : i32 to index
          %e2 = arith.index_cast %n2 : i32 to index
          %d = memref.alloc() : memref<64xi8, 2>
          scf.for %j = %c0 to %c4 step %c1_1 {
            scf.for %k = %c0 to %e1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %e2 step %c1_1 {
              scf.if %b {
                func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
                func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
              }
            }
          }
        }
      }
    }
    return
  }
}
