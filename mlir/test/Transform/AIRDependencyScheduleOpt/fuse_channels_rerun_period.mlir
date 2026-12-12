//===- fuse_channels_rerun_period.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -split-input-file | FileCheck %s
// RUN: air-opt %s -air-fuse-channels="sequential-loops=true" -split-input-file | FileCheck %s --check-prefix=SEQ

// A core sends a row from one L1 buffer in one loop, and another row from
// another in the next. Run once a dispatch, the two loops share a channel,
// concatenated: a task each.

// CHECK-LABEL: func.func @once
// CHECK: air.herd
// CHECK: air.channel.put {{.*}}@outA
// CHECK: air.channel.put {{.*}}@outA
// SEQ-LABEL: func.func @once
// SEQ: air.herd
// SEQ: air.channel.put {{.*}}@outA
// SEQ: air.channel.put {{.*}}@outA

module {
  air.channel @outA [1, 1]
  air.channel @outB [1, 1]
  func.func @once() {
    %c1 = arith.constant 1 : index
    %cn = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%cn, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c1024 = arith.constant 1024 : index
        %c8192 = arith.constant 8192 : index
        %ta, %la = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tb, %lb = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %ga = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %ta) -> (!air.async.token) {
          %g = air.channel.get async [%t] @outA[] (%la[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %g : !air.async.token
        }
        %gb = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tb) -> (!air.async.token) {
          %g = air.channel.get async [%t] @outB[] (%lb[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %g : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1024_h = arith.constant 1024 : index
          %c8192_h = arith.constant 8192 : index
          %cz = arith.constant 0.0 : f32
          %t1, %ba = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t2, %bb = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %pa = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t1) -> (!air.async.token) {
            memref.store %cz, %ba[%c0_h] : memref<1024xf32, 2>
            %p = air.channel.put async [%t] @outA[%tx, %ty] (%ba[] [] []) : (memref<1024xf32, 2>)
            scf.yield %p : !air.async.token
          }
          %pb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %pa) -> (!air.async.token) {
            memref.store %cz, %bb[%c0_h] : memref<1024xf32, 2>
            %p = air.channel.put async [%t] @outB[%tx, %ty] (%bb[] [] []) : (memref<1024xf32, 2>)
            scf.yield %p : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The same, the core running its herd's body four times in one dispatch (a
// launch of four iterations): each DMA channel then chains its transfers in
// one circular BD chain, a BD each transfer of its period. Apart, each channel
// repeats one buffer (a BD each); merged, the chain would take sixteen. They
// stay apart.

// CHECK-LABEL: func.func @rerun
// CHECK: air.herd
// CHECK: air.channel.put {{.*}}@outA
// CHECK: air.channel.put {{.*}}@outB
// SEQ-LABEL: func.func @rerun
// SEQ: air.herd
// SEQ: air.channel.put {{.*}}@outA
// SEQ: air.channel.put {{.*}}@outB

module {
  air.channel @outA [1, 1]
  air.channel @outB [1, 1]
  func.func @rerun() {
    %c1 = arith.constant 1 : index
    %cn = arith.constant 4 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%cn, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c1024 = arith.constant 1024 : index
        %c8192 = arith.constant 8192 : index
        %ta, %la = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tb, %lb = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %ga = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %ta) -> (!air.async.token) {
          %g = air.channel.get async [%t] @outA[] (%la[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %g : !air.async.token
        }
        %gb = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tb) -> (!air.async.token) {
          %g = air.channel.get async [%t] @outB[] (%lb[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %g : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1024_h = arith.constant 1024 : index
          %c8192_h = arith.constant 8192 : index
          %cz = arith.constant 0.0 : f32
          %t1, %ba = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t2, %bb = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %pa = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t1) -> (!air.async.token) {
            memref.store %cz, %ba[%c0_h] : memref<1024xf32, 2>
            %p = air.channel.put async [%t] @outA[%tx, %ty] (%ba[] [] []) : (memref<1024xf32, 2>)
            scf.yield %p : !air.async.token
          }
          %pb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %pa) -> (!air.async.token) {
            memref.store %cz, %bb[%c0_h] : memref<1024xf32, 2>
            %p = air.channel.put async [%t] @outB[%tx, %ty] (%bb[] [] []) : (memref<1024xf32, 2>)
            scf.yield %p : !air.async.token
          }
        }
      }
    }
    return
  }
}
