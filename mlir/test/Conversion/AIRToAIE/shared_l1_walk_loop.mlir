//===- shared_l1_walk_loop.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
// RUN: air-opt %s -air-to-aie='device=npu2 row-offset=2' --split-input-file | FileCheck %s

// A loop whose induction variable subscripts the shared buffer walks through
// it: all of its iterations are one production (or consumption). Each core
// takes the buffer once around its loop, so the two sides agree even though
// the producer takes four steps and the consumer two.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[PROD_TILE:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[CONS_TILE:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[CONS_TILE]])
// CHECK: aie.use_lock(%{{.*}}_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: scf.for
// CHECK-NOT: {{_prod_lock|_cons_lock}}
// CHECK: }
// CHECK: aie.use_lock(%{{.*}}_prod_lock, Release
// CHECK: aie.core(%[[PROD_TILE]])
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: scf.for
// CHECK-NOT: {{_prod_lock|_cons_lock}}
// CHECK: }
// CHECK: aie.use_lock(%{{.*}}_cons_lock, Release

module {
  air.channel @to_prod [1, 1]
  air.channel @from_cons [1, 1]
  func.func @walk(%a: memref<16xbf16>, %b: memref<16xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%aa=%a, %bb=%b) : memref<16xbf16>, memref<16xbf16> {
      air.channel.put @to_prod[] (%aa[] [] []) : (memref<16xbf16>)
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<16xbf16>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<16xbf16, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c4 = arith.constant 4 : index
          %c16 = arith.constant 16 : index
          %pad = arith.constant 0.0 : bf16
          %in = memref.alloc() : memref<16xbf16, 2>
          air.channel.get @to_prod[%tx, %ty] (%in[] [] []) : (memref<16xbf16, 2>)
          scf.for %i = %c0 to %c16 step %c4 {
            %v = vector.transfer_read %in[%i], %pad {in_bounds = [true]} : memref<16xbf16, 2>, vector<4xbf16>
            vector.transfer_write %v, %buf[%i] {in_bounds = [true]} : vector<4xbf16>, memref<16xbf16, 2>
          }
          memref.dealloc %in : memref<16xbf16, 2>
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c8 = arith.constant 8 : index
          %c16 = arith.constant 16 : index
          %pad = arith.constant 0.0 : bf16
          %out = memref.alloc() : memref<16xbf16, 2>
          scf.for %j = %c0 to %c16 step %c8 {
            %v = vector.transfer_read %buf[%j], %pad {in_bounds = [true]} : memref<16xbf16, 2>, vector<8xbf16>
            vector.transfer_write %v, %out[%j] {in_bounds = [true]} : vector<8xbf16>, memref<16xbf16, 2>
          }
          air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<16xbf16, 2>)
          memref.dealloc %out : memref<16xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// A walk inside a turn loop: the outer loop rewrites the whole buffer on every
// iteration, so the buffer changes hands once per outer iteration, around the
// inner walk.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[PROD_TILE:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[PROD_TILE]])
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: scf.for
// CHECK-NOT: {{_prod_lock|_cons_lock}}
// CHECK: }
// CHECK: aie.use_lock(%{{.*}}_cons_lock, Release

module {
  air.channel @to_prod [1, 1]
  air.channel @from_cons [1, 1]
  func.func @walk_in_turn(%a: memref<16xbf16>, %b: memref<16xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%aa=%a, %bb=%b) : memref<16xbf16>, memref<16xbf16> {
      air.channel.put @to_prod[] (%aa[] [] []) : (memref<16xbf16>)
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<16xbf16>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<16xbf16, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c3 = arith.constant 3 : index
          %c4 = arith.constant 4 : index
          %c16 = arith.constant 16 : index
          %pad = arith.constant 0.0 : bf16
          %in = memref.alloc() : memref<16xbf16, 2>
          scf.for %t = %c0 to %c3 step %c1_h {
            air.channel.get @to_prod[%tx, %ty] (%in[] [] []) : (memref<16xbf16, 2>)
            scf.for %i = %c0 to %c16 step %c4 {
              %v = vector.transfer_read %in[%i], %pad {in_bounds = [true]} : memref<16xbf16, 2>, vector<4xbf16>
              vector.transfer_write %v, %buf[%i] {in_bounds = [true]} : vector<4xbf16>, memref<16xbf16, 2>
            }
          }
          memref.dealloc %in : memref<16xbf16, 2>
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c3 = arith.constant 3 : index
          %c8 = arith.constant 8 : index
          %c16 = arith.constant 16 : index
          %pad = arith.constant 0.0 : bf16
          %out = memref.alloc() : memref<16xbf16, 2>
          scf.for %t = %c0 to %c3 step %c1_h {
            scf.for %j = %c0 to %c16 step %c8 {
              %v = vector.transfer_read %buf[%j], %pad {in_bounds = [true]} : memref<16xbf16, 2>, vector<8xbf16>
              vector.transfer_write %v, %out[%j] {in_bounds = [true]} : vector<8xbf16>, memref<16xbf16, 2>
            }
            air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<16xbf16, 2>)
          }
          memref.dealloc %out : memref<16xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// A call is opaque even when the loop hands it a slice the induction variable
// picks: the buffer changes hands once per iteration, as before.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[PROD_TILE:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[PROD_TILE]])
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: func.call @give
// CHECK: aie.use_lock(%{{.*}}_cons_lock, Release
// CHECK-NEXT: } {loop_annotation

module {
  air.channel @to_prod [1, 1]
  air.channel @from_cons [1, 1]
  func.func private @give(memref<8xbf16, 2>, memref<8xbf16, strided<[1], offset: ?>, 2>) attributes {link_with = "k.o"}
  func.func private @take(memref<8xbf16, strided<[1], offset: ?>, 2>, memref<8xbf16, 2>) attributes {link_with = "k.o"}
  func.func @call_slice(%a: memref<16xbf16>, %b: memref<16xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%aa=%a, %bb=%b) : memref<16xbf16>, memref<16xbf16> {
      air.channel.put @to_prod[] (%aa[] [] []) : (memref<16xbf16>)
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<16xbf16>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<16xbf16, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {link_with = "k.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c8 = arith.constant 8 : index
          %c16 = arith.constant 16 : index
          %in = memref.alloc() : memref<8xbf16, 2>
          scf.for %i = %c0 to %c16 step %c8 {
            air.channel.get @to_prod[%tx, %ty] (%in[] [] []) : (memref<8xbf16, 2>)
            %s = memref.subview %buf[%i] [8] [1] : memref<16xbf16, 2> to memref<8xbf16, strided<[1], offset: ?>, 2>
            func.call @give(%in, %s) : (memref<8xbf16, 2>, memref<8xbf16, strided<[1], offset: ?>, 2>) -> ()
          }
          memref.dealloc %in : memref<8xbf16, 2>
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {link_with = "k.o", x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c8 = arith.constant 8 : index
          %c16 = arith.constant 16 : index
          %out = memref.alloc() : memref<8xbf16, 2>
          scf.for %j = %c0 to %c16 step %c8 {
            %s = memref.subview %buf[%j] [8] [1] : memref<16xbf16, 2> to memref<8xbf16, strided<[1], offset: ?>, 2>
            func.call @take(%s, %out) : (memref<8xbf16, strided<[1], offset: ?>, 2>, memref<8xbf16, 2>) -> ()
            air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<8xbf16, 2>)
          }
          memref.dealloc %out : memref<8xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// Scalar loads and stores whose subscript is computed from the induction
// variable walk the buffer just the same.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[CONS_TILE:.*]] = aie.tile(0, 3)
// CHECK: aie.core(%[[CONS_TILE]])
// CHECK: aie.use_lock(%{{.*}}_cons_lock, AcquireGreaterEqual
// CHECK-NEXT: scf.for
// CHECK-NOT: {{_prod_lock|_cons_lock}}
// CHECK: }
// CHECK: aie.use_lock(%{{.*}}_prod_lock, Release

#rev = affine_map<(d0) -> (15 - d0)>
module {
  air.channel @to_prod [1, 1]
  air.channel @from_cons [1, 1]
  func.func @scalar_walk(%a: memref<16xbf16>, %b: memref<16xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%aa=%a, %bb=%b) : memref<16xbf16>, memref<16xbf16> {
      air.channel.put @to_prod[] (%aa[] [] []) : (memref<16xbf16>)
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<16xbf16>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<16xbf16, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %in = memref.alloc() : memref<16xbf16, 2>
          air.channel.get @to_prod[%tx, %ty] (%in[] [] []) : (memref<16xbf16, 2>)
          scf.for %i = %c0 to %c16 step %c1_h {
            %v = memref.load %in[%i] : memref<16xbf16, 2>
            memref.store %v, %buf[%i] : memref<16xbf16, 2>
          }
          memref.dealloc %in : memref<16xbf16, 2>
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %out = memref.alloc() : memref<16xbf16, 2>
          scf.for %j = %c0 to %c16 step %c1_h {
            %r = affine.apply #rev(%j)
            %v = memref.load %buf[%r] : memref<16xbf16, 2>
            memref.store %v, %out[%j] : memref<16xbf16, 2>
          }
          air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<16xbf16, 2>)
          memref.dealloc %out : memref<16xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// The induction variable stored as DATA into one element is not a walk: every
// iteration produces a new value, so the buffer changes hands per iteration.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[PROD_TILE:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[PROD_TILE]])
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: memref.store
// CHECK-NEXT: aie.use_lock(%{{.*}}_cons_lock, Release
// CHECK-NEXT: } {loop_annotation

module {
  air.channel @from_cons [1, 1]
  func.func @iv_as_data(%b: memref<4xindex>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%bb=%b) : memref<4xindex> {
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<4xindex>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<1xindex, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<1xindex, 2>
            attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          scf.for %i = %c0 to %c4 step %c1_h {
            memref.store %i, %buf[%c0] : memref<1xindex, 2>
          }
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<1xindex, 2>
            attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %out = memref.alloc() : memref<4xindex, 2>
          scf.for %i = %c0 to %c4 step %c1_h {
            %v = memref.load %buf[%c0] : memref<1xindex, 2>
            memref.store %v, %out[%i] : memref<4xindex, 2>
          }
          air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<4xindex, 2>)
          memref.dealloc %out : memref<4xindex, 2>
        }
      }
    }
    return
  }
}

// -----

// A loop that both stores into the buffer by the induction variable and calls a
// kernel on it keeps a handoff per iteration: the call is opaque.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[PROD_TILE:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[PROD_TILE]])
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK: func.call @give
// CHECK: aie.use_lock(%{{.*}}_cons_lock, Release
// CHECK-NEXT: } {loop_annotation

module {
  air.channel @to_prod [1, 1]
  air.channel @from_cons [1, 1]
  func.func private @give(memref<8xbf16, 2>, memref<16xbf16, 2>) attributes {link_with = "k.o"}
  func.func private @take(memref<16xbf16, 2>, memref<8xbf16, 2>) attributes {link_with = "k.o"}
  func.func @mixed(%a: memref<16xbf16>, %b: memref<16xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%aa=%a, %bb=%b) : memref<16xbf16>, memref<16xbf16> {
      air.channel.put @to_prod[] (%aa[] [] []) : (memref<16xbf16>)
      air.channel.get @from_cons[] (%bb[] [] []) : (memref<16xbf16>)
      air.segment @seg {
        %c1_s = arith.constant 1 : index
        %shared = memref.alloc() : memref<16xbf16, 2>
        air.herd @prod tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {link_with = "k.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %zero = arith.constant 0.0 : bf16
          %in = memref.alloc() : memref<8xbf16, 2>
          scf.for %i = %c0 to %c2 step %c1_h {
            air.channel.get @to_prod[%tx, %ty] (%in[] [] []) : (memref<8xbf16, 2>)
            memref.store %zero, %buf[%i] : memref<16xbf16, 2>
            func.call @give(%in, %buf) : (memref<8xbf16, 2>, memref<16xbf16, 2>) -> ()
          }
          memref.dealloc %in : memref<8xbf16, 2>
        }
        air.herd @cons tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s)
            args(%buf=%shared) : memref<16xbf16, 2>
            attributes {link_with = "k.o", x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %out = memref.alloc() : memref<8xbf16, 2>
          scf.for %i = %c0 to %c2 step %c1_h {
            func.call @take(%buf, %out) : (memref<16xbf16, 2>, memref<8xbf16, 2>) -> ()
            air.channel.put @from_cons[%tx, %ty] (%out[] [] []) : (memref<8xbf16, 2>)
          }
          memref.dealloc %out : memref<8xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// Three-way: two writer cores store the buffer by the induction variable and a
// DMA on the owner tile sends it out every iteration. The DMA takes the shared
// locks once per transfer, so the writers keep releasing once per iteration.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[MAIN_TILE:.*]] = aie.tile(0, 2)
// CHECK: aie.core(%[[MAIN_TILE]])
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}_prod_lock, AcquireGreaterEqual
// CHECK-NEXT: memref.store
// CHECK-NEXT: aie.use_lock(%{{.*}}_cons_lock, Release

module {
  air.channel @out_chan []
  func.func @three_way_walk(%arg0: memref<128xbf16>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg1, %arg2) in (%arg3=%c1, %arg4=%c1) args(%arg5=%arg0) : memref<128xbf16> {
      %c16 = arith.constant 16 : index
      %c8 = arith.constant 8 : index
      %c1_2 = arith.constant 1 : index
      air.channel.get @out_chan[] (%arg5[] [%c16, %c8] [%c8, %c1_2]) : (memref<128xbf16>)
      air.segment @seg {
        %alloc = memref.alloc() : memref<8xbf16, 2 : i32>
        %c1_3 = arith.constant 1 : index
        air.herd @helper tile (%arg6, %arg7) in (%arg8=%c1_3, %arg9=%c1_3) args(%arg10=%alloc) : memref<8xbf16, 2 : i32> attributes {x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0 = arith.constant 0 : index
          %c1_7 = arith.constant 1 : index
          %c16_8 = arith.constant 16 : index
          %c7 = arith.constant 7 : index
          %one = arith.constant 1.0 : bf16
          scf.for %i = %c0 to %c16_8 step %c1_7 {
            %j = arith.andi %i, %c7 : index
            memref.store %one, %arg10[%j] : memref<8xbf16, 2 : i32>
          }
        }
        air.herd @main tile (%arg6, %arg7) in (%arg8=%c1_3, %arg9=%c1_3) args(%arg10=%alloc) : memref<8xbf16, 2 : i32> attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0 = arith.constant 0 : index
          %c1_7 = arith.constant 1 : index
          %c16_8 = arith.constant 16 : index
          %c7 = arith.constant 7 : index
          %two = arith.constant 2.0 : bf16
          scf.for %i = %c0 to %c16_8 step %c1_7 {
            %j = arith.andi %i, %c7 : index
            memref.store %two, %arg10[%j] : memref<8xbf16, 2 : i32>
            air.channel.put @out_chan[] (%arg10[] [] []) : (memref<8xbf16, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
