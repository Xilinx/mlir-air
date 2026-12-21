//===- loop_tokens.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-dependency | FileCheck %s

// A get in an inner loop, at an offset of the inner induction variable, and a
// put after the inner loop: the put waits for the inner loop. Comparing the
// put with the outer loop's earlier iterations reads the inner get's pattern
// after the inner loop has been rebuilt.

// CHECK-LABEL: func.func @nested_loop_offsets
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %{{.*}})
// CHECK: %[[INNER:.*]] = scf.for {{.*}} iter_args(%[[J:.*]] = %{{.*}})
// CHECK: %[[G:.*]] = air.channel.get async [%[[J]]]  @in[]
// CHECK: %[[Y:.*]] = air.wait_all async [%[[G]]]
// CHECK: scf.yield %[[Y]]
// CHECK: %[[P:.*]] = air.channel.put async [%[[INNER]]]  @out[]
// CHECK: %[[Y2:.*]] = air.wait_all async [%[[P]]]
// CHECK: scf.yield %[[Y2]]

// A get in a branch in a loop writes what the get of the earlier iteration
// wrote: it waits for the loop's carried token.

// CHECK-LABEL: func.func @branch_in_loop
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[IF:.*]] = scf.if
// CHECK: air.channel.get async [%[[T]]]  @in[]
// CHECK: air.wait_all async [%[[T]], %[[IF]]]

// An air.execute with a result in a loop waits for the earlier iterations,
// which may still read the result.

// CHECK-LABEL: func.func @value_in_loop
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[L:.*]], %[[V:.*]] = air.execute [%[[T]]] -> (i32)
// CHECK-NEXT: memref.load
// CHECK: %[[S:.*]] = air.execute [%[[L]]]
// CHECK-NEXT: memref.store %[[V]]
// CHECK: air.wait_all async [%[[S]]]

// A buffer allocated and freed in the loop body: the token the loop yields
// does not wait for the free.

// CHECK-LABEL: func.func @local_buffer
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: %[[A:.*]], %{{.*}} = air.execute -> (memref<16xi32, 2>)
// CHECK: %[[G:.*]] = air.channel.get async [%[[T]], %[[A]]]  @in[]
// CHECK: %[[P:.*]] = air.channel.put async [%[[G]]]  @out[]
// CHECK: air.execute [%[[P]]]
// CHECK-NEXT: memref.dealloc
// CHECK: %[[Y:.*]] = air.wait_all async [%[[P]]]
// CHECK: scf.yield %[[Y]]

// A loop from the input whose token iter_arg is unused: its result does not
// wait for its initial token, so the call after it waits for both.

// CHECK-LABEL: func.func @input_loop_init
// CHECK: %[[W:.*]] = air.channel.get async  @in[]
// CHECK: %[[L:.*]] = scf.for
// CHECK: air.execute [%[[W]], %[[L]]] {
// CHECK-NEXT: func.call @use

// An air.execute from the input with a result, in a loop: it waits for the
// earlier iterations, which may still read the result.

// CHECK-LABEL: func.func @input_execute_in_loop
// CHECK: scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
// CHECK: air.execute [%[[T]]] -> (i32)

module {
  air.channel @in [1]
  air.channel @out [1]

  func.func @nested_loop_offsets() {
    %c1 = arith.constant 1 : index
    air.segment @s {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %buf = memref.alloc() : memref<4x16xi32, 1>
      scf.for %i = %c0 to %c4 step %c1_s {
        scf.for %j = %c0 to %c4 step %c1_s {
          air.channel.get @in[] (%buf[%j, %c0] [%c1_s, %c16] [%c16, %c1_s]) : (memref<4x16xi32, 1>)
        }
        air.channel.put @out[] (%buf[%i, %c0] [%c1_s, %c16] [%c16, %c1_s]) : (memref<4x16xi32, 1>)
      }
      memref.dealloc %buf : memref<4x16xi32, 1>
    }
    return
  }

  func.func @branch_in_loop(%c: i1) {
    %c1 = arith.constant 1 : index
    air.segment @s2 args(%cc=%c) : i1 {
      %c0 = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %buf = memref.alloc() : memref<16xi32, 1>
      scf.for %i = %c0 to %c4 step %c1_s {
        scf.if %cc {
          air.channel.get @in[] (%buf[] [] []) : (memref<16xi32, 1>)
        }
      }
      memref.dealloc %buf : memref<16xi32, 1>
    }
    return
  }

  func.func @value_in_loop(%a: memref<4xi32>, %b: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %v = memref.load %a[%i] : memref<4xi32>
      memref.store %v, %b[%i] : memref<4xi32>
    }
    return
  }

  func.func @local_buffer() {
    %c1 = arith.constant 1 : index
    air.herd @h tile (%tx, %ty) in (%sx=%c1, %sy=%c1) {
      %c0 = arith.constant 0 : index
      %c1_h = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1_h {
        %buf = memref.alloc() : memref<16xi32, 2>
        air.channel.get @in[] (%buf[] [] []) : (memref<16xi32, 2>)
        air.channel.put @out[] (%buf[] [] []) : (memref<16xi32, 2>)
        memref.dealloc %buf : memref<16xi32, 2>
      }
    }
    return
  }

  func.func private @use(memref<16xi32>, memref<16xi32>)

  func.func @input_loop_init(%a: memref<16xi32>, %b: memref<16xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %w = air.channel.get async @in[] (%a[] [] []) : (memref<16xi32>)
    %l = scf.for %i = %c0 to %c2 step %c1 iter_args(%t = %w) -> (!air.async.token) {
      %g = air.channel.get async @in[] (%b[] [] []) : (memref<16xi32>)
      scf.yield %g : !air.async.token
    }
    func.call @use(%a, %b) : (memref<16xi32>, memref<16xi32>) -> ()
    return
  }

  func.func @input_execute_in_loop(%a: memref<4xi32>, %b: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %t, %v = air.execute -> (i32) {
        %x = memref.load %a[%i] : memref<4xi32>
        air.execute_terminator %x : i32
      }
      air.wait_all [%t]
      memref.store %v, %b[%i] : memref<4xi32>
    }
    return
  }
}
