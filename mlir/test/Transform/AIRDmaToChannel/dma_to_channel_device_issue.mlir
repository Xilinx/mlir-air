//===- dma_to_channel_device_issue.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dma-to-channel -canonicalize -cse -split-input-file -verify-diagnostics | FileCheck %s

// An L3 put whose offset uses a value the core loads from L1 is split: the
// host part is hoisted onto the put, and an air.channel.issue in the herd
// carries the device part as an i64 element offset.

// CHECK-DAG: #[[HOSTMAP:.*]] = affine_map<()[s0] -> (s0 * 32768 + 7)>
// CHECK-LABEL: func.func @split
// CHECK: air.launch (%[[L:.*]]) in
// CHECK: %[[HOST:.*]] = affine.apply #[[HOSTMAP]]()[%[[L]]]
// CHECK: air.channel.put @cin[{{.*}}] (%{{.*}}[%[[HOST]]] [1024] [1]) {air.device_issue = 0 : i64}
// CHECK: air.herd @router
// CHECK: %[[V:.*]] = memref.load
// CHECK: %[[E:.*]] = arith.index_cast %[[V]] : i32 to index
// CHECK: %[[E64:.*]] = arith.index_cast %[[E]] : index to i64
// CHECK: %[[DEV:.*]] = arith.muli %[[E64]], %c1024_i64 : i64
// CHECK: air.channel.issue @cin[%{{.*}}, %{{.*}}] offset(%[[DEV]] : i64) {issue_id = 0 : i64}
// CHECK: air.herd @mvm
// CHECK: air.channel.get @cin
module {
  air.channel @cin [1, 1]
  func.func @split(%arg0: memref<65536xi32>) {
    %c2 = arith.constant 2 : index
    air.launch (%lx) in (%ls=%c2) args(%a0=%arg0) : memref<65536xi32> {
      air.segment @seg args(%s0=%a0, %layer=%lx) : memref<65536xi32>, index {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0, %l=%layer) : memref<65536xi32>, index {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          %off = affine.apply affine_map<()[s0, s1] -> (s0 * 32768 + s1 * 1024 + 7)>()[%l, %e]
          air.channel.put @cin[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
        }
        air.herd @mvm tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<1024xi32, 2 : i32>
          air.channel.get @cin[%tx, %ty] (%buf[] [] []) : (memref<1024xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// The device offset of a multi-dimensional access is folded through its
// strides into one element offset.

// CHECK-LABEL: func.func @strided
// CHECK: air.channel.put @cin2[{{.*}}] (%{{.*}}[0, 0] [4, 256] [256, 1]) {air.device_issue = 0 : i64}
// CHECK: air.herd @router
// CHECK: %[[E:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK: %[[DEV:.*]] = arith.muli %[[E]], %c256_i64 : i64
// CHECK: air.channel.issue @cin2[%{{.*}}, %{{.*}}] offset(%[[DEV]] : i64)
module {
  air.channel @cin2 [1, 1]
  func.func @strided(%arg0: memref<64x256xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<64x256xi32> {
      air.segment @seg args(%s0=%a0) : memref<64x256xi32> {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0) : memref<64x256xi32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c256 = arith.constant 256 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          air.channel.put @cin2[%tx, %ty] (%w[%e, %c0] [%c4, %c256] [%c256, %c1_0]) : (memref<64x256xi32>)
        }
        air.herd @mvm tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<1024xi32, 2 : i32>
          air.channel.get @cin2[%tx, %ty] (%buf[] [] []) : (memref<1024xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @cin3 [1, 1]
  func.func @nonlinear(%arg0: memref<65536xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<65536xi32> {
      air.segment @seg args(%s0=%a0) : memref<65536xi32> {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0) : memref<65536xi32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          %off = affine.apply affine_map<()[s0] -> ((s0 * 1024) mod 4096)>()[%e]
          // expected-error@+1 {{offset depends on a value computed in the herd, but is not a host part plus a linear function of the core's values}}
          air.channel.put @cin3[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @cin4 [1, 1]
  func.func @device_size(%arg0: memref<65536xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<65536xi32> {
      air.segment @seg args(%s0=%a0) : memref<65536xi32> {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0) : memref<65536xi32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          // expected-error@+1 {{sizes and strides of a transfer cannot depend on a value computed in the herd; only its offset can}}
          air.channel.put @cin4[%tx, %ty] (%w[%e] [%e] [%c1_0]) : (memref<65536xi32>)
        }
      }
    }
    return
  }
}

// -----

// An L2 put whose offset the core computes, received by that core: the
// memtile descriptor keeps only the constant part.

// CHECK-LABEL: func.func @l2_put
// CHECK: air.segment
// CHECK: air.channel.put @row[] (%{{.*}}[0, 0] [1, 256] [256, 1]) {air.device_issue = {{[0-9]+}} : i64}
// CHECK: air.herd @fwd
// CHECK: %[[E:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK: %[[DEV:.*]] = arith.muli %[[E]], %c256_i64 : i64
// CHECK: air.channel.issue @row[] offset(%[[DEV]] : i64)
// CHECK: air.channel.get @row[]
module {
  air.channel @row []
  func.func @l2_put() {
    air.launch () in () {
      air.segment @seg {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%l2) : memref<8x256xi32, 1 : i32> {
          %c0 = arith.constant 0 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          air.channel.put @row[] (%w[%e, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 1 : i32>)
          air.channel.get @row[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// The same put in a core loop leaves the herd in a loop of its own, one put
// per trip; the core's loop keeps only the issue.

// CHECK-LABEL: func.func @l2_put_loop
// CHECK: air.segment
// CHECK: scf.for
// CHECK-NEXT: air.channel.put @row4[] (%{{.*}}[0, 0] [1, 256] [256, 1]) {air.device_issue = {{[0-9]+}} : i64}
// CHECK: air.herd @fwd
// CHECK: scf.for
// CHECK-NOT: air.channel.put
// CHECK: air.channel.issue @row4[] offset(%{{.*}} : i64)
// CHECK-NEXT: air.channel.get @row4[]
module {
  air.channel @row4 []
  func.func @l2_put_loop() {
    air.launch () in () {
      air.segment @seg {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%l2) : memref<8x256xi32, 1 : i32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %i = %c0 to %c4 step %c1_0 {
            %buf = memref.alloc() : memref<256xi32, 2 : i32>
            %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
            %e = arith.index_cast %v : i32 to index
            air.channel.put @row4[] (%w[%e, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 1 : i32>)
            air.channel.get @row4[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
            memref.dealloc %buf : memref<256xi32, 2 : i32>
          }
        }
      }
    }
    return
  }
}

// -----

// An L1 get whose destination the core computes: its own descriptor, started
// by the core before the get.

// CHECK-LABEL: func.func @l1_get
// CHECK: air.herd @fwd
// CHECK: air.channel.issue @win[] offset(%{{.*}} : i64)
// CHECK: air.channel.get @win[] (%{{.*}}[0, 0] [1, 256] [256, 1]) {air.device_issue = {{[0-9]+}} : i64}
module {
  air.channel @win []
  func.func @l1_get(%arg0: memref<256xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<256xi32> {
      air.channel.put @win[] (%a0[] [] []) : (memref<256xi32>)
      air.segment @seg {
        %c1 = arith.constant 1 : index
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %c0 = arith.constant 0 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %slots = memref.alloc() : memref<8x256xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          air.channel.get @win[] (%slots[%e, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// A segment's L2 put with a run-time outermost size: the largest stays on the
// op, and the host sets the run-time one.

// CHECK-LABEL: func.func @l2_length
// CHECK: air.segment
// CHECK: %[[N:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: air.channel.issue @kv[] length(%[[N]]) {air.length_bound = 8 : i64, issue_id = {{[0-9]+}} : i64}
// CHECK: air.channel.put @kv[] (%{{.*}}[] [] []) {air.device_issue = {{[0-9]+}} : i64}
module {
  air.channel @kv []
  func.func @l2_length(%arg0: i32) {
    air.launch () in () args(%n0=%arg0) : i32 {
      air.segment @seg args(%n=%n0) : i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        %len = arith.index_cast %n : i32 to index
        air.channel.put @kv[] (%l2[%c0, %c0] [%len, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          air.channel.get @kv[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// An L3 put's run-time size goes through control packets only when the launch
// asks for it.

// CHECK-LABEL: func.func @l3_length
// CHECK: air.channel.put @xin[] (%{{.*}}[] [] []) {air.device_issue = {{[0-9]+}} : i64}
// CHECK: air.segment
// CHECK: air.channel.issue @xin[] length(%{{.*}}) {air.length_bound = 8 : i64
module {
  air.channel @xin []
  func.func @l3_length(%arg0: memref<8x256xi32>, %arg1: i32) {
    air.launch () in () args(%a0=%arg0, %n0=%arg1) : memref<8x256xi32>, i32 attributes {air.host_issue_lengths} {
      air.segment @seg args(%x=%a0, %n=%n0) : memref<8x256xi32>, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %len = arith.index_cast %n : i32 to index
        air.channel.put @xin[] (%x[%c0, %c0] [%len, %c256] [%c256, %c1]) : (memref<8x256xi32>)
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          air.channel.get @xin[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @row2 []
  func.func @l2_host_offset() {
    air.launch () in () {
      air.segment @seg {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%l2) : memref<8x256xi32, 1 : i32> {
          %c0 = arith.constant 0 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          %off = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%e, %tx]
          // expected-error@+1 {{offset adds a core-computed value to one that is not a constant; only an L3 transfer can take both}}
          air.channel.put @row2[] (%w[%off, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 1 : i32>)
          air.channel.get @row2[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// An L3 put the core starts from a loop with a static trip count keeps one
// host put, armed once and counted four times, and the core issues it on
// every iteration.

// CHECK-LABEL: func.func @l3_in_loop
// CHECK: air.channel.put @cin5[{{.*}}] (%{{.*}}[0] [1024] [1]) {air.device_issue = 0 : i64, air.device_issue_count = 4 : i64}
// CHECK: air.herd @router
// CHECK: scf.for
// CHECK: air.channel.issue @cin5[%{{.*}}, %{{.*}}] offset(%{{.*}} : i64) {issue_id = 0 : i64}
module {
  air.channel @cin5 [1, 1]
  func.func @l3_in_loop(%arg0: memref<65536xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<65536xi32> {
      air.segment @seg args(%s0=%a0) : memref<65536xi32> {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0) : memref<65536xi32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %i = %c0 to %c4 step %c1_0 {
            %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
            %e = arith.index_cast %v : i32 to index
            %off = arith.muli %e, %c1024 : index
            air.channel.put @cin5[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
          }
        }
      }
    }
    return
  }
}

// -----

// A run-time trip count: the host cannot count the starts, so it waits on none
// (count 0) and the core starts them without a completion token.

// CHECK-LABEL: func.func @l3_in_run_time_loop
// CHECK: air.channel.put @cin6[{{.*}}] {{.*}}air.device_issue_count = 0 : i64
// CHECK: air.herd @router
// CHECK: scf.for
// CHECK: air.channel.issue @cin6

module {
  air.channel @cin6 [1, 1]
  func.func @l3_in_run_time_loop(%arg0: memref<65536xi32>, %arg1: index) {
    air.launch () in () args(%a0=%arg0, %n=%arg1) : memref<65536xi32>, index {
      air.segment @seg args(%s0=%a0, %sn=%n) : memref<65536xi32>, index {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0, %hn=%sn) : memref<65536xi32>, index {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %i = %c0 to %hn step %c1_0 {
            %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
            %e = arith.index_cast %v : i32 to index
            %off = arith.muli %e, %c1024 : index
            air.channel.put @cin6[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
          }
        }
      }
    }
    return
  }
}

// -----

// A start under a condition in a counted loop: the host cannot know how many
// starts to wait for, so it waits on none.

// CHECK-LABEL: func.func @l3_in_loop_under_condition
// CHECK: air.channel.put @cin7[{{.*}}] {{.*}}air.device_issue_count = 0 : i64
// CHECK: air.herd @router
// CHECK: scf.if
// CHECK: air.channel.issue @cin7

module {
  air.channel @cin7 [1, 1]
  func.func @l3_in_loop_under_condition(%arg0: memref<65536xi32>) {
    air.launch () in () args(%a0=%arg0) : memref<65536xi32> {
      air.segment @seg args(%s0=%a0) : memref<65536xi32> {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0) : memref<65536xi32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c4 = arith.constant 4 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %i = %c0 to %c4 step %c1_0 {
            %odd = arith.cmpi ult, %i, %c2 : index
            scf.if %odd {
              %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
              %e = arith.index_cast %v : i32 to index
              %off = arith.muli %e, %c1024 : index
              air.channel.put @cin7[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
            }
          }
        }
      }
    }
    return
  }
}

// -----

// A run-time loop inside a counted one: the starts cannot be counted either,
// and the put leaves both loops.

// CHECK-LABEL: func.func @l3_in_run_time_loop_nest
// CHECK: air.channel.put @cin8[{{.*}}] {{.*}}air.device_issue_count = 0 : i64
// CHECK: air.herd @router
// CHECK: scf.for
// CHECK: scf.for
// CHECK: air.channel.issue @cin8

module {
  air.channel @cin8 [1, 1]
  func.func @l3_in_run_time_loop_nest(%arg0: memref<65536xi32>, %arg1: index) {
    air.launch () in () args(%a0=%arg0, %n=%arg1) : memref<65536xi32>, index {
      air.segment @seg args(%s0=%a0, %sn=%n) : memref<65536xi32>, index {
        %c1 = arith.constant 1 : index
        air.herd @router tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%s0, %hn=%sn) : memref<65536xi32>, index {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c1024 = arith.constant 1024 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %j = %c0 to %c2 step %c1_0 {
            scf.for %i = %c0 to %hn step %c1_0 {
              %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
              %e = arith.index_cast %v : i32 to index
              %off = arith.muli %e, %c1024 : index
              air.channel.put @cin8[%tx, %ty] (%w[%off] [%c1024] [%c1_0]) : (memref<65536xi32>)
            }
          }
        }
      }
    }
    return
  }
}

// -----

// A core that starts two L2 transfers before receiving the first would patch
// the one descriptor while the first start is still queued.

module {
  air.channel @row2 []
  func.func @l2_put_burst() {
    air.launch () in () {
      air.segment @seg {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%l2) : memref<8x256xi32, 1 : i32> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          scf.for %i = %c0 to %c4 step %c1_0 {
            %v = memref.load %topk[%i] : memref<16xi32, 2 : i32>
            %e = arith.index_cast %v : i32 to index
            // expected-error@+1 {{an L2 transfer whose offset a core computes must be received by that core, in the same block, before it starts another}}
            air.channel.put @row2[] (%w[%e, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 1 : i32>)
          }
          scf.for %i = %c0 to %c4 step %c1_0 {
            air.channel.get @row2[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}

// -----

// Another core receives the transfer: the issuing core cannot tell when the
// descriptor is free again.

module {
  air.channel @row3 []
  func.func @l2_put_other_receiver() {
    air.launch () in () {
      air.segment @seg {
        %c1 = arith.constant 1 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%w=%l2) : memref<8x256xi32, 1 : i32> {
          %c0 = arith.constant 0 : index
          %topk = memref.alloc() : memref<16xi32, 2 : i32>
          %v = memref.load %topk[%c0] : memref<16xi32, 2 : i32>
          %e = arith.index_cast %v : i32 to index
          // expected-error@+1 {{an L2 transfer whose offset a core computes must be received by that core, in the same block, before it starts another}}
          air.channel.put @row3[] (%w[%e, %c0] [1, 256] [256, 1]) : (memref<8x256xi32, 1 : i32>)
        }
        air.herd @recv tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          air.channel.get @row3[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

// L2 transfers with a run-time outermost size in a loop of their segment form
// host chains: each op is tagged with its issue, and the issue, carrying the
// dispatch's length, is placed before the loop.

// CHECK-LABEL: func.func @l2_length_loop
// CHECK: air.segment
// CHECK: %[[N:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK-DAG: air.channel.issue @kin[] length(%[[N]]) {air.host_chain, air.length_bound = 8 : i64, issue_id = {{[0-9]+}} : i64}
// CHECK-DAG: air.channel.issue @kout[] length(%[[N]]) {air.host_chain, air.length_bound = 8 : i64, issue_id = {{[0-9]+}} : i64}
// CHECK: scf.for
// CHECK-DAG: air.channel.get @kin[] (%{{.*}}[] [] []) {air.host_chain = {{[0-9]+}} : i64}
// CHECK-DAG: air.channel.put @kout[] (%{{.*}}[] [] []) {air.host_chain = {{[0-9]+}} : i64}
// CHECK-NOT: air.device_issue
module {
  air.channel @kin []
  air.channel @kout []
  func.func @l2_length_loop(%arg0: memref<8x256xi32>, %arg1: i32) {
    air.launch () in () args(%x0=%arg0, %n0=%arg1) : memref<8x256xi32>, i32 {
      air.segment @seg args(%x=%x0, %n=%n0) : memref<8x256xi32>, i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c256 = arith.constant 256 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        scf.for %t = %c0 to %c2 step %c1 {
          %len = arith.index_cast %n : i32 to index
          air.channel.get @kin[] (%l2[%c0, %c0] [%len, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
          air.channel.put @kout[] (%l2[%c0, %c0] [%len, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%h=%x) : memref<8x256xi32> {
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          air.channel.get @kout[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @kin2 []
  func.func @l2_length_from_trip(%arg0: i32) {
    air.launch () in () args(%n0=%arg0) : i32 {
      air.segment @seg args(%n=%n0) : i32 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c256 = arith.constant 256 : index
        %l2 = memref.alloc() : memref<8x256xi32, 1 : i32>
        scf.for %t = %c1 to %c2 step %c1 {
          // expected-error@+1 {{a run-time size of a transfer in a loop of its segment must be the same in every trip: it is computed in the loop}}
          air.channel.get @kin2[] (%l2[%c0, %c0] [%t, %c256] [%c256, %c1]) : (memref<8x256xi32, 1 : i32>)
        }
        air.herd @fwd tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
          %buf = memref.alloc() : memref<256xi32, 2 : i32>
          air.channel.put @kin2[] (%buf[] [] []) : (memref<256xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
