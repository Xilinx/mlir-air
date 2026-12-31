//===- air_token_relay.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-dependency -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A relay through two cores of one herd, chosen by the tile index: the lead
// writes its part between "empty" and "mid", its partner its part between
// "mid" and "full", and the lead's DMA sends the buffer between "full" and
// "empty". The lead's write is not released into "full", the token its put
// acquires, but into "mid", which feeds it: the partner releases "full" only
// after acquiring "mid". Each core's copy of the other's role is never run
// there and is not checked against its transfers.

// CHECK-LABEL: aie.device
// CHECK-DAG: %[[EMPTY:.*]] = aie.lock(%[[T:.*]], {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l1{{[0-9]*}}_token0"}
// CHECK-DAG: %[[MID:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token1"}
// CHECK-DAG: %[[FULL:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token2"}
// CHECK: aie.core
// CHECK: aie.use_lock(%[[MID]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[FULL]], Release, %{{.*}})
// CHECK: aie.mem(%[[T]])
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<16xi32, 2 : i32>
// CHECK-NEXT: aie.use_lock(%[[EMPTY]], Release, %{{.*}})
// CHECK: aie.core
// CHECK: aie.use_lock(%[[EMPTY]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[MID]], Release, %{{.*}})

module {
  air.channel @out []
  func.func @relay(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// The partner releases "full" before it acquires "mid": "mid" does not feed
// "full", and nothing orders the lead's write before its DMA's read.

module {
  air.channel @out []
  func.func @relay_broken(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              // expected-note @below {{this access}}
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              // expected-error @below {{an access of the same positions before it must be released into that token, or into one that feeds it}}
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.release %f
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// "full" starts with a count: the DMA may take it before the lead writes, so
// "mid" does not feed it.

module {
  air.channel @out []
  func.func @relay_full_starts_nonempty(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              // expected-note @below {{this access}}
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              // expected-error @below {{an access of the same positions before it must be released into that token, or into one that feeds it}}
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// The partner releases two of "full" for one of "mid": the DMA's second
// transfer may run before the lead's next write.

module {
  air.channel @out []
  func.func @relay_releases_two(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              // expected-note @below {{this access}}
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              // expected-error @below {{an access of the same positions before it must be released into that token, or into one that feeds it}}
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f amount(2)
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// A release of "full" in a branch no core takes (the herd has one column)
// does not break the relay.

// CHECK-LABEL: @relay_dead_release
module {
  air.channel @out []
  func.func @relay_dead_release(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f
            }
            %c_dead = arith.cmpi eq, %tx, %k1 : index
            scf.if %c_dead {
              air.token.release %f
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// "mid" starts with a count: the partner may take it and release "full"
// before the lead writes, so "mid" does not feed "full".

module {
  air.channel @out []
  func.func @relay_mid_starts_nonempty(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              // expected-note @below {{this access}}
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              // expected-error @below {{an access of the same positions before it must be released into that token, or into one that feeds it}}
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// The partner releases "full" twice for one "mid": the second release gives
// the DMA a count that no write of the lead comes before.

module {
  air.channel @out []
  func.func @relay_releases_twice(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%buf, %e=%empty, %m=%mid, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k0 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              // expected-note @below {{this access}}
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              // expected-error @below {{an access of the same positions before it must be released into that token, or into one that feeds it}}
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              air.token.acquire %m
              memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
              air.token.release %f
              air.token.release %f
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}

// -----

// A relay through three cores: "mid" feeds "mid2", which feeds "full". The
// lead is the middle core, so that both others reach its tile's locks.

// CHECK: aie.device
// CHECK-DAG: %[[EMPTY3:.*]] = aie.lock(%[[T3:.*]], {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l1{{[0-9]*}}_token0"}
// CHECK-DAG: %[[MID3:.*]] = aie.lock(%[[T3]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token1"}
// CHECK-DAG: %[[MID23:.*]] = aie.lock(%[[T3]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token2"}
// CHECK-DAG: %[[FULL3:.*]] = aie.lock(%[[T3]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l1{{[0-9]*}}_token3"}
// CHECK: aie.core
// CHECK: aie.use_lock(%[[MID23]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[FULL3]], Release, %{{.*}})
// CHECK: aie.mem(%[[T3]])
// CHECK: aie.use_lock(%[[FULL3]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<16xi32, 2 : i32>
// CHECK-NEXT: aie.use_lock(%[[EMPTY3]], Release, %{{.*}})
// CHECK: aie.core(%[[T3]])
// CHECK: aie.use_lock(%[[EMPTY3]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[MID3]], Release, %{{.*}})
// CHECK: aie.core
// CHECK: aie.use_lock(%[[MID3]], AcquireGreaterEqual, %{{.*}})
// CHECK: aie.use_lock(%[[MID23]], Release, %{{.*}})
// CHECK-LABEL: @relay_three_hops
module {
  air.channel @out []
  func.func @relay_three_hops(%arg0: memref<4x16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<4x16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %buf = memref.alloc() : memref<16xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<16xi32, 2 : i32>
        %mid = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %mid2 = air.token.alloc %buf : memref<16xi32, 2 : i32>
        %full = air.token.alloc %buf : memref<16xi32, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c3) args(%b=%buf, %e=%empty, %m=%mid, %m2=%mid2, %f=%full) : memref<16xi32, 2 : i32>, !air.token, !air.token, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k4 = arith.constant 4 : index
          %k8 = arith.constant 8 : index
          %lead = arith.cmpi eq, %ty, %k1 : index
          scf.for %i = %k0 to %k4 step %k1 {
            %v = arith.index_cast %i : index to i32
            scf.if %lead {
              air.token.acquire %e
              memref.store %v, %b[%k0] : memref<16xi32, 2 : i32>
              air.token.release %m
              air.token.acquire %f
              air.channel.put @out[] (%b[] [] []) : (memref<16xi32, 2 : i32>)
              air.token.release %e
            } else {
              %second = arith.cmpi eq, %ty, %k0 : index
              scf.if %second {
                air.token.acquire %m
                memref.store %v, %b[%k4] : memref<16xi32, 2 : i32>
                air.token.release %m2
              } else {
                air.token.acquire %m2
                memref.store %v, %b[%k8] : memref<16xi32, 2 : i32>
                air.token.release %f
              }
            }
          }
        }
        memref.dealloc %buf : memref<16xi32, 2 : i32>
      }
      %c0_1 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c4_1 = arith.constant 4 : index
      %c16_1 = arith.constant 16 : index
      air.channel.get @out[] (%o[%c0_1, %c0_1] [%c4_1, %c16_1] [%c16_1, %c1_1]) : (memref<4x16xi32>)
    }
    return
  }
}
