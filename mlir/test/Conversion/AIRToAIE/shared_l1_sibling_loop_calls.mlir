//===- shared_l1_sibling_loop_calls.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s
// RUN: air-opt %s -air-dependency -air-to-aie='device=npu2 row-offset=2' 2>/dev/null | FileCheck %s

// A core pair that hands two buffers to each other (the row-split GEMM's
// shared dequant, fused_prefill device._gemm_rs): each core fills its own
// buffer with a call and takes its partner's with another (the call's last
// memref is what it writes: here a buffer of its own), once per K step,
// in either of two sibling loops (two kinds of pass, their trip counts run-time
// values), the pair's bodies alike. Each call hands its buffer over once: the
// locks go around the call, in whichever loop it is, not around both loops
// in the loop that holds them. There, each core would hold its own buffer for
// the whole outer iteration and wait on its partner's, which the partner
// releases only at the end of its own: neither starts. The second run has
// each call in an air.execute of its own, as an async body has them.

// CHECK-DAG: %[[T0:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[T1:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[T1]])
// CHECK: scf.for
// CHECK-NOT: aie.use_lock({{.*}}shared
// CHECK: scf.for
// CHECK: aie.use_lock(%[[P0:.*]]_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @fill
// CHECK-NEXT: aie.use_lock(%[[P0]]_cons_lock, Release
// CHECK-NEXT: aie.use_lock(%[[P1:.*]]_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @take
// CHECK-NEXT: aie.use_lock(%[[P1]]_prod_lock, Release
// CHECK: scf.for
// CHECK: aie.use_lock(%[[P0]]_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @fill
// CHECK-NEXT: aie.use_lock(%[[P0]]_cons_lock, Release
// CHECK-NEXT: aie.use_lock(%[[P1]]_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @take
// CHECK-NEXT: aie.use_lock(%[[P1]]_prod_lock, Release
// CHECK: aie.core(%[[T0]])
// CHECK: scf.for
// CHECK-NOT: aie.use_lock({{.*}}shared
// CHECK: scf.for
// CHECK: aie.use_lock(%[[P1]]_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @fill
// CHECK-NEXT: aie.use_lock(%[[P1]]_cons_lock, Release
// CHECK-NEXT: aie.use_lock(%[[P0]]_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @take
// CHECK-NEXT: aie.use_lock(%[[P0]]_prod_lock, Release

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
            scf.for %k = %c0 to %e1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %e2 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
          }
        }
        air.herd @c1 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%mine=%h1, %theirs=%h0, %n1=%x2, %n2=%y2) : memref<64xi8, 2>, memref<64xi8, 2>, i32, i32 attributes {x_loc = 0, y_loc = 3} {
          %c0 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %e1 = arith.index_cast %n1 : i32 to index
          %e2 = arith.index_cast %n2 : i32 to index
          %d = memref.alloc() : memref<64xi8, 2>
          scf.for %j = %c0 to %c4 step %c1_1 {
            scf.for %k = %c0 to %e1 step %c1_1 {
              func.call @fill(%mine) : (memref<64xi8, 2>) -> ()
              func.call @take(%theirs, %d) : (memref<64xi8, 2>, memref<64xi8, 2>) -> ()
            }
            scf.for %k = %c0 to %e2 step %c1_1 {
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
