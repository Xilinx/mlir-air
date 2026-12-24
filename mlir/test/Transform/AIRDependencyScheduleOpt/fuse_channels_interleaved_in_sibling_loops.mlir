//===- fuse_channels_interleaved_in_sibling_loops.mlir ----------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels="aggressive-mode=L1" -split-input-file | FileCheck %s

// A core runs two loops one after the other (a causal attention's key blocks
// before its diagonal, then those on it; where one ends is known at run time),
// each taking a K block and then a V block into the same two buffers. The K
// channels of the two loops fill one buffer and become one, and so do the V
// channels. K and V then take turns in each loop: they are interleaved onto
// one channel too, as in a single loop, not left as two channels of loops one
// after the other.

// CHECK-LABEL: func.func @two_loops_k_then_v
// CHECK: air.herd
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[CH:[a-z0-9_]+]][{{.*}}] (%[[K:[a-z0-9_]+]][
// CHECK: air.channel.get{{.*}}@[[CH]][{{.*}}] (%[[V:[a-z0-9_]+]][
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[CH]][{{.*}}] (%[[K]][
// CHECK: air.channel.get{{.*}}@[[CH]][{{.*}}] (%[[V]][

module {
  air.channel @k0 [1, 1]
  air.channel @v0 [1, 1]
  air.channel @k1 [1, 1]
  air.channel @v1 [1, 1]
  func.func @two_loops_k_then_v() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async args(%m=%a0) : index {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %c2048 = arith.constant 2048 : index
        %mid = arith.muli %m, %c256 : index
        %tk, %kl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %tv, %vl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %2 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tk) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k0[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %3 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tv) -> (!air.async.token) {
          %p = air.channel.put async [%t] @v0[] (%vl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %4 = scf.for %i = %mid to %c2048 step %c256 iter_args(%t = %2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k1[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %5 = scf.for %i = %mid to %c2048 step %c256 iter_args(%t = %3) -> (!air.async.token) {
          %p = air.channel.put async [%t] @v1[] (%vl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %6 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hm=%mid) : index {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c1024_h = arith.constant 1024 : index
          %c2048_h = arith.constant 2048 : index
          %zero = arith.constant 0.0 : bf16
          %tbk, %bk = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %tbv, %bv = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %ta, %acc = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %t0 = air.wait_all async [%tbk, %tbv, %ta]
          %7 = scf.for %i = %c0_h to %hm step %c256_h iter_args(%t = %t0) -> (!air.async.token) {
            %gk = air.channel.get async [%t] @k0[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %gv = air.channel.get async [%gk] @v0[%x, %y] (%bv[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gv] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %8 = scf.for %i = %hm to %c2048_h step %c256_h iter_args(%t = %7) -> (!air.async.token) {
            %gk = air.channel.get async [%t] @k1[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %gv = air.channel.get async [%gk] @v1[%x, %y] (%bv[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gv] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %td = air.execute [%8] {
            memref.dealloc %bk : memref<256xbf16, 2>
            memref.dealloc %bv : memref<256xbf16, 2>
            memref.dealloc %acc : memref<256xbf16, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// The second loop takes V and then K: the two channels are not taken in one
// order in every loop, so they are not interleaved as one; K's gets and V's
// stay on channels of their own, each filling its own buffer.

// CHECK-LABEL: func.func @second_loop_v_then_k
// CHECK: air.herd
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[K:[a-z0-9_]+]][{{.*}}] (%[[BK:[a-z0-9_]+]][
// CHECK: air.channel.get{{.*}}@[[V:[a-z0-9_]+]][{{.*}}] (%[[BV:[a-z0-9_]+]][
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[V]][{{.*}}] (%[[BV]][
// CHECK: air.channel.get{{.*}}@[[K]][{{.*}}] (%[[BK]][

module {
  air.channel @k0 [1, 1]
  air.channel @v0 [1, 1]
  air.channel @k1 [1, 1]
  air.channel @v1 [1, 1]
  func.func @second_loop_v_then_k() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async args(%m=%a0) : index {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %c2048 = arith.constant 2048 : index
        %mid = arith.muli %m, %c256 : index
        %tk, %kl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %tv, %vl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %2 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tk) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k0[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %3 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tv) -> (!air.async.token) {
          %p = air.channel.put async [%t] @v0[] (%vl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %4 = scf.for %i = %mid to %c2048 step %c256 iter_args(%t = %2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k1[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %5 = scf.for %i = %mid to %c2048 step %c256 iter_args(%t = %3) -> (!air.async.token) {
          %p = air.channel.put async [%t] @v1[] (%vl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %6 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hm=%mid) : index {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c1024_h = arith.constant 1024 : index
          %c2048_h = arith.constant 2048 : index
          %zero = arith.constant 0.0 : bf16
          %tbk, %bk = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %tbv, %bv = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %ta, %acc = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %t0 = air.wait_all async [%tbk, %tbv, %ta]
          %7 = scf.for %i = %c0_h to %hm step %c256_h iter_args(%t = %t0) -> (!air.async.token) {
            %gk = air.channel.get async [%t] @k0[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %gv = air.channel.get async [%gk] @v0[%x, %y] (%bv[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gv] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %8 = scf.for %i = %hm to %c2048_h step %c256_h iter_args(%t = %7) -> (!air.async.token) {
            %gv = air.channel.get async [%t] @v1[%x, %y] (%bv[] [] []) : (memref<256xbf16, 2>)
            %gk = air.channel.get async [%gv] @k1[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gk] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %td = air.execute [%8] {
            memref.dealloc %bk : memref<256xbf16, 2>
            memref.dealloc %bv : memref<256xbf16, 2>
            memref.dealloc %acc : memref<256xbf16, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// The second loop takes K only: not every loop holding one of the channels
// holds both, so they are not interleaved as one.

// CHECK-LABEL: func.func @second_loop_k_only
// CHECK: air.herd
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[K:[a-z0-9_]+]][{{.*}}] (%[[BK:[a-z0-9_]+]][
// CHECK-NOT: @[[K]]
// CHECK: air.channel.get{{.*}} (%[[BV:[a-z0-9_]+]][
// CHECK: scf.for
// CHECK: air.channel.get{{.*}}@[[K]][{{.*}}] (%[[BK]][

module {
  air.channel @k0 [1, 1]
  air.channel @v0 [1, 1]
  air.channel @k1 [1, 1]
  air.channel @v1 [1, 1]
  func.func @second_loop_k_only() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%a0, %a1) in (%a2=%c1, %a3=%c1) {
      %1 = air.segment @seg async args(%m=%a0) : index {
        %c0 = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %c2048 = arith.constant 2048 : index
        %mid = arith.muli %m, %c256 : index
        %tk, %kl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %tv, %vl2 = air.execute -> (memref<2048xbf16, 1>) {
          %al = memref.alloc() : memref<2048xbf16, 1>
          air.execute_terminator %al : memref<2048xbf16, 1>
        }
        %2 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tk) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k0[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %3 = scf.for %i = %c0 to %mid step %c256 iter_args(%t = %tv) -> (!air.async.token) {
          %p = air.channel.put async [%t] @v0[] (%vl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %4 = scf.for %i = %mid to %c2048 step %c256 iter_args(%t = %2) -> (!air.async.token) {
          %p = air.channel.put async [%t] @k1[] (%kl2[%i] [%c256] [%c1_s]) : (memref<2048xbf16, 1>)
          scf.yield %p : !air.async.token
        }
        %6 = air.herd @h async tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hm=%mid) : index {
          %c0_h = arith.constant 0 : index
          %c256_h = arith.constant 256 : index
          %c1024_h = arith.constant 1024 : index
          %c2048_h = arith.constant 2048 : index
          %zero = arith.constant 0.0 : bf16
          %tbk, %bk = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %tbv, %bv = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %ta, %acc = air.execute -> (memref<256xbf16, 2>) {
            %al = memref.alloc() : memref<256xbf16, 2>
            air.execute_terminator %al : memref<256xbf16, 2>
          }
          %t0 = air.wait_all async [%tbk, %tbv, %ta]
          %7 = scf.for %i = %c0_h to %hm step %c256_h iter_args(%t = %t0) -> (!air.async.token) {
            %gk = air.channel.get async [%t] @k0[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %gv = air.channel.get async [%gk] @v0[%x, %y] (%bv[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gv] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %8 = scf.for %i = %hm to %c2048_h step %c256_h iter_args(%t = %7) -> (!air.async.token) {
            %gk = air.channel.get async [%t] @k1[%x, %y] (%bk[] [] []) : (memref<256xbf16, 2>)
            %c = air.execute [%gk] {
              linalg.fill ins(%zero : bf16) outs(%acc : memref<256xbf16, 2>)
            }
            scf.yield %c : !air.async.token
          }
          %td = air.execute [%8] {
            memref.dealloc %bk : memref<256xbf16, 2>
            memref.dealloc %bv : memref<256xbf16, 2>
            memref.dealloc %acc : memref<256xbf16, 2>
          }
        }
      }
    }
    return
  }
}
