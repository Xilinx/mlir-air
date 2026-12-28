//===- guarded_hoist_core_data_guard.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dma-to-channel -verify-diagnostics

// A transfer the host starts once it is hoisted, under a guard on a value the
// core loads from its memory, or addressed by one: the host cannot tell
// whether to start it, or where. The pass fails rather than start it at the
// wrong points.

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @guard_on_core_data(%arg0: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%lx) in (%sx=%c1) args(%la=%arg0) : memref<64xi32> {
    %1 = air.segment @seg async args(%sa=%la) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      %2 = air.herd @herd async tile (%tx, %ty) in (%nx=%c2, %ny=%c1_0) args(%h=%sa) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %lt, %lv = air.execute -> (index) {
          %lm = memref.alloc() : memref<1xi32, 2>
          %ld = memref.load %lm[%c0] : memref<1xi32, 2>
          %li = arith.index_cast %ld : i32 to index
          air.execute_terminator %li : index
        }
        air.wait_all [%lt]
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %8 = affine.if #set()[%lv, %ty] -> !air.async.token {
            // expected-error @+1 {{is under a condition on data the core reads from memory}}
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            affine.yield %11 : !air.async.token
          } else {
            %11 = air.wait_all async [%carry, %t]
            affine.yield %11 : !air.async.token
          }
          %9 = air.dma_memcpy_nd async [%8] (%h[%7] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          %td = air.execute [%9] {
            memref.dealloc %buf : memref<16xi32, 2>
          }
          scf.yield %9 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// The write-back's offset is chosen by a value the core loads.

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @offset_on_core_data(%arg0: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%lx) in (%sx=%c1) args(%la=%arg0) : memref<64xi32> {
    %1 = air.segment @seg async args(%sa=%la) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      %2 = air.herd @herd async tile (%tx, %ty) in (%nx=%c2, %ny=%c1_0) args(%h=%sa) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %lt, %lv = air.execute -> (index) {
          %lm = memref.alloc() : memref<1xi32, 2>
          %ld = memref.load %lm[%c0] : memref<1xi32, 2>
          %li = arith.index_cast %ld : i32 to index
          air.execute_terminator %li : index
        }
        air.wait_all [%lt]
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %8 = air.wait_all async [%carry, %t]
          %o = affine.if #set()[%lv, %ty] -> index {
            affine.yield %7 : index
          } else {
            affine.yield %5 : index
          }
          // expected-error @+1 {{is addressed by data the core reads from memory}}
          %9 = air.dma_memcpy_nd async [%8] (%h[%o] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          %td = air.execute [%9] {
            memref.dealloc %buf : memref<16xi32, 2>
          }
          scf.yield %9 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// The guard reads a loaded value through an affine.if passing it on.

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @guard_through_value_choice(%arg0: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%lx) in (%sx=%c1) args(%la=%arg0) : memref<64xi32> {
    %1 = air.segment @seg async args(%sa=%la) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      %2 = air.herd @herd async tile (%tx, %ty) in (%nx=%c2, %ny=%c1_0) args(%h=%sa) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %lt, %lv = air.execute -> (index) {
          %lm = memref.alloc() : memref<1xi32, 2>
          %ld = memref.load %lm[%c0] : memref<1xi32, 2>
          %li = arith.index_cast %ld : i32 to index
          air.execute_terminator %li : index
        }
        air.wait_all [%lt]
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %sel = affine.if #set()[%tx, %ty] -> index {
            affine.yield %lv : index
          } else {
            affine.yield %c0 : index
          }
          %8 = affine.if #set()[%sel, %ty] -> !air.async.token {
            // expected-error @+1 {{is under a condition on data the core reads from memory}}
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            affine.yield %11 : !air.async.token
          } else {
            %11 = air.wait_all async [%carry, %t]
            affine.yield %11 : !air.async.token
          }
          %o = affine.if #set()[%tx, %ty] -> index {
            affine.yield %7 : index
          } else {
            affine.yield %5 : index
          }
          %9 = air.dma_memcpy_nd async [%8] (%h[%o] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          %td = air.execute [%9] {
            memref.dealloc %buf : memref<16xi32, 2>
          }
          scf.yield %9 : !air.async.token
        }
      }
    }
  }
  return
}

// -----

// The guard is an scf.if on a loaded value.

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @scf_if_on_core_data(%arg0: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %0 = air.launch async (%lx) in (%sx=%c1) args(%la=%arg0) : memref<64xi32> {
    %1 = air.segment @seg async args(%sa=%la) : memref<64xi32> {
      %c2 = arith.constant 2 : index
      %c1_0 = arith.constant 1 : index
      %2 = air.herd @herd async tile (%tx, %ty) in (%nx=%c2, %ny=%c1_0) args(%h=%sa) : memref<64xi32> {
        %c0 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c16 = arith.constant 16 : index
        %c32 = arith.constant 32 : index
        %lt, %lv = air.execute -> (index) {
          %lm = memref.alloc() : memref<1xi32, 2>
          %ld = memref.load %lm[%c0] : memref<1xi32, 2>
          %li = arith.index_cast %ld : i32 to index
          air.execute_terminator %li : index
        }
        air.wait_all [%lt]
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %cnd = arith.cmpi eq, %lv, %c0 : index
          %8 = scf.if %cnd -> !air.async.token {
            // expected-error @+1 {{is under a condition on data the core reads from memory}}
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            scf.yield %11 : !air.async.token
          } else {
            %11 = air.wait_all async [%carry, %t]
            scf.yield %11 : !air.async.token
          }
          %o = affine.if #set()[%tx, %ty] -> index {
            affine.yield %7 : index
          } else {
            affine.yield %5 : index
          }
          %9 = air.dma_memcpy_nd async [%8] (%h[%o] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
          %td = air.execute [%9] {
            memref.dealloc %buf : memref<16xi32, 2>
          }
          scf.yield %9 : !air.async.token
        }
      }
    }
  }
  return
}
