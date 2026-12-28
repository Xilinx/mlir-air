//===- guarded_hoist_shapes.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -air-dma-to-channel | FileCheck %s

// A read under an affine.if and its write-back are hoisted together, the
// guard cloned as an scf.if on the hoisted induction variables. An affine.if
// choosing a value keeps its choice, and a guard without results gets a token
// for the ops after it to wait for.

// An affine.if yields the write-back's offset: the cloned scf.if yields it
// too, under its condition.

// CHECK-LABEL: func.func @offset_from_guard
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[GUARD:.*]] = scf.if {{.*}} -> (!air.async.token)
// CHECK: air.channel.put
// CHECK: %[[OFF:.*]] = scf.if {{.*}} -> (index)
// CHECK: air.channel.get async [%[[GUARD]], {{.*}}] {{.*}}[%[[OFF]]]
// CHECK-NOT: scf.parallel
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @offset_from_guard(%arg0: memref<64xi32>) {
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
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %8 = affine.if #set()[%tx, %ty] -> !air.async.token {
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


// The guard yields no token: the cloned guard yields one, which the
// write-back waits for.

// CHECK-LABEL: func.func @resultless_guard
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[GUARD:.*]] = scf.if {{.*}} -> (!air.async.token)
// CHECK: air.channel.put
// CHECK: air.channel.get async [%[[GUARD]],
// CHECK-NOT: scf.parallel
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @resultless_guard(%arg0: memref<64xi32>) {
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
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          affine.if #set()[%tx, %ty] {
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            air.wait_all [%11]
          }
          %8 = air.wait_all async [%carry, %t]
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

// An affine.if chooses the offset of a transfer hoisted alone: the hoisted
// transfer takes the choice at each point (flattened, it took the then
// value everywhere).

// CHECK-LABEL: func.func @offset_choice
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[OFF:.*]] = scf.if {{.*}} -> (index)
// CHECK: air.channel.get async {{.*}}[%[[OFF]]]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @offset_choice(%arg0: memref<64xi32>) {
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

// An affine.if choosing the offset also passes a token on: it is kept as an
// scf.if yielding both.

// CHECK-LABEL: func.func @offset_with_token
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[IF:.*]]:2 = scf.if {{.*}} -> (!air.async.token, index)
// CHECK: air.channel.get async {{.*}}[%[[IF]]#1]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @offset_with_token(%arg0: memref<64xi32>) {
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
          %tk, %o = affine.if #set()[%tx, %ty] -> (!air.async.token, index) {
            affine.yield %8, %7 : !air.async.token, index
          } else {
            affine.yield %8, %5 : !air.async.token, index
          }
          %9 = air.dma_memcpy_nd async [%tk] (%h[%o] [%c16] [%c1_1], %buf[] [] []) : (memref<64xi32>, memref<16xi32, 2>)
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

// The else branch computes its offset: the computation is hoisted into the
// branch of the cloned scf.if.

// CHECK-LABEL: func.func @else_computes_offset
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[GUARD:.*]] = scf.if {{.*}} -> (!air.async.token)
// CHECK: air.channel.put
// CHECK: %[[OFF:.*]] = scf.if {{.*}} -> (index)
// CHECK: } else {
// CHECK-NEXT: %[[E:.*]] = arith.muli
// CHECK-NEXT: scf.yield %[[E]]
// CHECK: air.channel.get async [%[[GUARD]], {{.*}}] {{.*}}[%[[OFF]]]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @else_computes_offset(%arg0: memref<64xi32>) {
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
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %8 = affine.if #set()[%tx, %ty] -> !air.async.token {
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            affine.yield %11 : !air.async.token
          } else {
            %11 = air.wait_all async [%carry, %t]
            affine.yield %11 : !air.async.token
          }
          %o = affine.if #set()[%tx, %ty] -> index {
            affine.yield %7 : index
          } else {
            %e = arith.muli %tx, %c32 : index
            affine.yield %e : index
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

// The same for a transfer hoisted alone.

// CHECK-LABEL: func.func @else_computes_offset_alone
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: %[[OFF:.*]] = scf.if {{.*}} -> (index)
// CHECK: } else {
// CHECK-NEXT: %[[E:.*]] = arith.muli
// CHECK-NEXT: scf.yield %[[E]]
// CHECK: air.channel.get async {{.*}}[%[[OFF]]]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @else_computes_offset_alone(%arg0: memref<64xi32>) {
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
          %o = affine.if #set()[%tx, %ty] -> index {
            affine.yield %7 : index
          } else {
            %e = arith.muli %tx, %c32 : index
            affine.yield %e : index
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

// The read's guard yields its token and the write-back's offset: the cloned
// guard yields both, and the read waits for the loop's carry.

// CHECK-LABEL: func.func @guard_yields_offset
// CHECK: air.launch
// CHECK: scf.parallel
// CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}})
// CHECK: %[[IF:.*]]:2 = scf.if {{.*}} -> (!air.async.token, index)
// CHECK: air.channel.put async [%[[CARRY]]]
// CHECK: air.channel.get async [%[[IF]]#0, %[[CARRY]]] {{.*}}[%[[IF]]#1]
// CHECK: air.segment

#set = affine_set<()[s0, s1] : (s0 == 0, s1 == 0)>
func.func @guard_yields_offset(%arg0: memref<64xi32>) {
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
        %3 = air.wait_all async
        %4 = scf.for %k = %c0 to %c2_2 step %c1_1 iter_args(%carry = %3) -> (!air.async.token) {
          %5 = arith.muli %tx, %c32 : index
          %6 = arith.muli %k, %c16 : index
          %7 = arith.addi %5, %6 : index
          %t, %buf = air.execute -> (memref<16xi32, 2>) {
            %alloc = memref.alloc() : memref<16xi32, 2>
            air.execute_terminator %alloc : memref<16xi32, 2>
          }
          %8, %o = affine.if #set()[%tx, %ty] -> (!air.async.token, index) {
            %11 = air.dma_memcpy_nd async [%carry, %t] (%buf[] [] [], %h[%7] [%c16] [%c1_1]) : (memref<16xi32, 2>, memref<64xi32>)
            affine.yield %11, %7 : !air.async.token, index
          } else {
            %11 = air.wait_all async [%carry, %t]
            affine.yield %11, %5 : !air.async.token, index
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
