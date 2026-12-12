//===- fuse_channels_core_steps.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -split-input-file | FileCheck %s

// A core runs four loops one after the other, reading three L2 buffers
// (x, dy, w) in a different mix in each: [x, dy, w], [dy, w], [dy, w, x],
// [w, x]. The memtile has one loop per channel. Merged into one channel, the
// memtile's end is rebuilt as the core's program: one loop per core loop,
// sending in the order that loop reads. (Pairing the channels' transfers one
// by one sent [x, dy] in every loop, the core reading dy where x came.)

// CHECK-LABEL: func.func @four_passes
// CHECK: air.segment
// CHECK: %{{.*}}, %[[X:.*]] = air.execute
// CHECK: %{{.*}}, %[[DY:.*]] = air.execute
// CHECK: %{{.*}}, %[[W:.*]] = air.execute
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK-NOT: air.channel.put
// CHECK: air.herd
// CHECK-COUNT-10: air.channel.get {{.*}}@chA_x[

module {
  air.channel @chA_x [1, 1]
  air.channel @chA_dy [1, 1]
  air.channel @chA_w [1, 1]
  air.channel @chB_dy [1, 1]
  air.channel @chB_w [1, 1]
  air.channel @chC_dy [1, 1]
  air.channel @chC_w [1, 1]
  air.channel @chC_x [1, 1]
  air.channel @chD_w [1, 1]
  air.channel @chD_x [1, 1]
  func.func @four_passes() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c1024 = arith.constant 1024 : index
        %c8192 = arith.constant 8192 : index
        %tx, %x = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tdy, %dy = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tw, %w = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %p1 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p5 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_dy = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%tx_, %ty_) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1024_h = arith.constant 1024 : index
          %c8192_h = arith.constant 8192 : index
          %t1, %bx = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t2, %bdy = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t3, %bw = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          // pass A: [x, dy, w] a trip
          %la = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t3) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chA_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chA_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chA_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g3 : !air.async.token
          }
          // pass B: [dy, w] a trip
          %lb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %la) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chB_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chB_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g2 : !air.async.token
          }
          // pass C: dx = f(dy, w, x)
          %lc = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lb) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chC_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chC_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chC_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g3 : !air.async.token
          }
          // pass D: a contribution of (w, x)
          %ld = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lc) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chD_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chD_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g2 : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The same, with work in each of the core's loops besides reading.

// CHECK-LABEL: func.func @four_passes_computing
// CHECK: air.segment
// CHECK: %{{.*}}, %[[X:.*]] = air.execute
// CHECK: %{{.*}}, %[[DY:.*]] = air.execute
// CHECK: %{{.*}}, %[[W:.*]] = air.execute
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK-NOT: air.channel.put
// CHECK: air.herd
// CHECK-COUNT-10: air.channel.get {{.*}}@chA_x[

module {
  air.channel @chA_x [1, 1]
  air.channel @chA_dy [1, 1]
  air.channel @chA_w [1, 1]
  air.channel @chB_dy [1, 1]
  air.channel @chB_w [1, 1]
  air.channel @chC_dy [1, 1]
  air.channel @chC_w [1, 1]
  air.channel @chC_x [1, 1]
  air.channel @chD_w [1, 1]
  air.channel @chD_x [1, 1]
  func.func @four_passes_computing() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c1024 = arith.constant 1024 : index
        %c8192 = arith.constant 8192 : index
        %tx, %x = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tdy, %dy = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tw, %w = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %p1 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p5 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_dy = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%tx_, %ty_) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1024_h = arith.constant 1024 : index
          %c8192_h = arith.constant 8192 : index
          %t1, %bx = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t2, %bdy = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t3, %bw = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          // pass A: [x, dy, w] a trip
          %la = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t3) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chA_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chA_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chA_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %cz = arith.constant 0.0 : f32
            memref.store %cz, %bx[%c0_h] : memref<1024xf32, 2>
            scf.yield %g3 : !air.async.token
          }
          // pass B: [dy, w] a trip
          %lb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %la) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chB_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chB_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %cz = arith.constant 0.0 : f32
            memref.store %cz, %bx[%c0_h] : memref<1024xf32, 2>
            scf.yield %g2 : !air.async.token
          }
          // pass C: dx = f(dy, w, x)
          %lc = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lb) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chC_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chC_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chC_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            %cz = arith.constant 0.0 : f32
            memref.store %cz, %bx[%c0_h] : memref<1024xf32, 2>
            scf.yield %g3 : !air.async.token
          }
          // pass D: a contribution of (w, x)
          %ld = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lc) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chD_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chD_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            %cz = arith.constant 0.0 : f32
            memref.store %cz, %bx[%c0_h] : memref<1024xf32, 2>
            scf.yield %g2 : !air.async.token
          }
        }
      }
    }
    return
  }
}

// -----

// The same, in a launch of four iterations: the core runs its herd's body
// four times in one dispatch, so each of its DMA channels chains its
// transfers in one circular BD chain, a BD for each transfer of its period.
// Merged as above, the channel's period would be its whole run (x, dy, w in a
// different mix in each loop); each loop reads all three buffers instead --
// a buffer a loop does not use is filled there too -- so the channel moves one
// pattern, three BDs. The memtile serves the four loops alike: one nest, in a
// loop over them.

// CHECK-LABEL: func.func @four_passes_rerun
// CHECK: air.segment
// CHECK: %{{.*}}, %[[X:.*]] = air.execute
// CHECK: %{{.*}}, %[[DY:.*]] = air.execute
// CHECK: %{{.*}}, %[[W:.*]] = air.execute
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c4
// CHECK-NEXT: scf.for
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[X]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[DY]][
// CHECK-NEXT: air.channel.put {{.*}}@chA_x[] (%[[W]][
// CHECK-NOT: air.channel.put
// CHECK: air.herd
// CHECK: %{{.*}}, %[[BX:.*]] = air.execute
// CHECK: %{{.*}}, %[[BDY:.*]] = air.execute
// CHECK: %{{.*}}, %[[BW:.*]] = air.execute
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BX]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BDY]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BW]]
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BX]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BDY]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BW]]
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BX]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BDY]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BW]]
// CHECK: scf.for
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BX]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BDY]]
// CHECK-NEXT: air.channel.get {{.*}}@chA_x[{{.*}}] (%[[BW]]
// CHECK-NOT: @chA_dy
// CHECK-NOT: @chA_w

module {
  air.channel @chA_x [1, 1]
  air.channel @chA_dy [1, 1]
  air.channel @chA_w [1, 1]
  air.channel @chB_dy [1, 1]
  air.channel @chB_w [1, 1]
  air.channel @chC_dy [1, 1]
  air.channel @chC_w [1, 1]
  air.channel @chC_x [1, 1]
  air.channel @chD_w [1, 1]
  air.channel @chD_x [1, 1]
  func.func @four_passes_rerun() {
    %c1 = arith.constant 1 : index
    %c4l = arith.constant 4 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c4l, %a3=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c1024 = arith.constant 1024 : index
        %c8192 = arith.constant 8192 : index
        %tx, %x = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tdy, %dy = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %tw, %w = air.execute -> (memref<8192xf32, 1>) {
          %al = memref.alloc() : memref<8192xf32, 1>
          air.execute_terminator %al : memref<8192xf32, 1>
        }
        %p1 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p2 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p3 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chA_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p4 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %p5 = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chB_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_dy = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tdy) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_dy[] (%dy[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chC_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chC_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_w = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tw) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_w[] (%w[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %q_chD_x = scf.for %i = %c0 to %c8192 step %c1024 iter_args(%t = %tx) -> (!air.async.token) {
          %p = air.channel.put async [%t] @chD_x[] (%x[%i] [%c1024] [%c1_s]) : (memref<8192xf32, 1>)
          scf.yield %p : !air.async.token
        }
        %h = air.herd @h async tile (%tx_, %ty_) in (%sx=%c1_s, %sy=%c1_s) {
          %c0_h = arith.constant 0 : index
          %c1024_h = arith.constant 1024 : index
          %c8192_h = arith.constant 8192 : index
          %t1, %bx = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t2, %bdy = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          %t3, %bw = air.execute -> (memref<1024xf32, 2>) {
            %al = memref.alloc() : memref<1024xf32, 2>
            air.execute_terminator %al : memref<1024xf32, 2>
          }
          // pass A: [x, dy, w] a trip
          %la = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %t3) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chA_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chA_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chA_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g3 : !air.async.token
          }
          // pass B: [dy, w] a trip
          %lb = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %la) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chB_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chB_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g2 : !air.async.token
          }
          // pass C: dx = f(dy, w, x)
          %lc = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lb) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chC_dy[%tx_, %ty_] (%bdy[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chC_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g3 = air.channel.get async [%g2] @chC_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g3 : !air.async.token
          }
          // pass D: a contribution of (w, x)
          %ld = scf.for %i = %c0_h to %c8192_h step %c1024_h iter_args(%t = %lc) -> (!air.async.token) {
            %g1 = air.channel.get async [%t] @chD_w[%tx_, %ty_] (%bw[] [] []) : (memref<1024xf32, 2>)
            %g2 = air.channel.get async [%g1] @chD_x[%tx_, %ty_] (%bx[] [] []) : (memref<1024xf32, 2>)
            scf.yield %g2 : !air.async.token
          }
        }
      }
    }
    return
  }
}
