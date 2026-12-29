//===- air_defer_host_loop_waits.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-defer-host-loop-waits -split-input-file %s | FileCheck %s

// Each trip feeds its rows of A and drains its rows of C. The trips do not
// touch each other's data, so a trip's transfers wait only for the previous
// trip's on their own queue (subchannel and direction): the loop carries one
// token per queue, and a trip's feed no longer waits for the previous trip's
// drain. What waited on the loop waits on every queue's last transfer.

// CHECK-LABEL: func.func @window
// CHECK:       %[[R:.*]]:2 = scf.for %{{.*}} iter_args(%[[TP:.*]] = %[[T0:.*]], %[[TG:.*]] = %[[T0]]) -> (!air.async.token, !air.async.token) {
// CHECK:         %[[P:.*]] = air.channel.put async [%[[TP]]] @In[]
// CHECK:         %[[G:.*]] = air.channel.get async [%[[TG]]] @Out[]
// CHECK:         scf.yield %[[P]], %[[G]]
// CHECK:       %[[DONE:.*]] = air.wait_all async [%[[R]]#0, %[[R]]#1]
// CHECK:       air.wait_all [%[[DONE]]]
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @window(%A: memref<64x64xi32>, %C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%a = %A, %c = %C, %nn = %n) : memref<64x64xi32>, memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %p = air.channel.put async [%t] @In[] (%a[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Each trip reads the rows the trip before wrote: its trips are left in order.
// (A trip that reads and writes only its own rows would not hold them.)

// CHECK-LABEL: func.func @reads_written
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @reads_written(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c1 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %prow = arith.subi %row, %c8 : index
        %p = air.channel.put async [%t] @In[] (%c[%prow, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Every trip writes the same rows of C: its trips are left in order.

// CHECK-LABEL: func.func @same_rows
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @Out [1]
  func.func @same_rows(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %g = air.channel.get async [%t] @Out[] (%c[%c0, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Two launch operands bound to one buffer: trip i reads rows (i - 1) * 8 of
// it and writes rows i * 8, so each trip reads what the one before wrote. The
// trips are left in order.

// CHECK-LABEL: func.func @aliased
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @aliased(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%a = %C, %c = %C, %nn = %n) : memref<64x64xi32>, memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c1 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %prow = arith.subi %row, %c8 : index
        %p = air.channel.put async [%t] @In[] (%a[%prow, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// The write's offset moves with the trip but not apart: trips 2k and 2k + 1
// write the same rows (i floordiv 2). The trips are left in order.

// CHECK-LABEL: func.func @floordiv_rows
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @Out [1]
  func.func @floordiv_rows(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = affine.apply affine_map<(d0) -> ((d0 floordiv 2) * 8)>(%i)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Each trip writes 16 rows from row i * 8: a size larger than the step, so
// consecutive trips overlap. The trips are left in order.

// CHECK-LABEL: func.func @overlapping_rows
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @Out [1]
  func.func @overlapping_rows(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c16 = arith.constant 16 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c16, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// Two drains of one buffer on two subchannels, the second after the first in
// the trip (the dependency analysis orders the writes to one buffer): they
// touch different rows, so the order goes, and each waits only for the previous
// trip's drain on its own subchannel.

// CHECK-LABEL: func.func @disjoint_queues
// CHECK:       scf.for %{{.*}} iter_args(%[[T0:.*]] = %{{.*}}, %[[T1:.*]] = %{{.*}}) -> (!air.async.token, !air.async.token) {
// CHECK:         %[[G0:.*]] = air.channel.get async [%[[T0]]] @Out[%c0]
// CHECK:         %[[G1:.*]] = air.channel.get async [%[[T1]]] @Out[%c1]
// CHECK:         scf.yield %[[G0]], %[[G1]]
module {
  air.channel @Out [2]
  func.func @disjoint_queues(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %row1 = arith.addi %row, %c4 : index
        %g0 = air.channel.get async [%t] @Out[%c0] (%c[%row, %c0] [%c4, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g1 = air.channel.get async [%g0] @Out[%c1] (%c[%row1, %c0] [%c4, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g1 : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// One operand is a view of the other's buffer: only a function's argument is
// known to be its own buffer, so the trips are left in order.

// CHECK-LABEL: func.func @view_operand
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @view_operand(%C: memref<64x64xi32>, %n: index) {
    %v = memref.subview %C[8, 0] [56, 64] [1, 1] : memref<64x64xi32> to memref<56x64xi32, strided<[64, 1], offset: 512>>
    %0 = air.launch async () in () args(%a = %v, %c = %C, %nn = %n) : memref<56x64xi32, strided<[64, 1], offset: 512>>, memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %p = air.channel.put async [%t] @In[] (%a[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<56x64xi32, strided<[64, 1], offset: 512>>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// The trip reaches the rows through an i8 value, which wraps: two rows that
// differ in index may be one row. The trips are left in order.

// CHECK-LABEL: func.func @narrow_offset
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @Out [2]
  func.func @narrow_offset(%C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%c = %C, %nn = %n) : memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %i8 = arith.index_cast %i : index to i8
        %c32_i8 = arith.constant 32 : i8
        %r8 = arith.muli %i8, %c32_i8 : i8
        %row = arith.index_castui %r8 : i8 to index
        %g = air.channel.get async [%t] @Out[%c0] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %g : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}

// -----

// The loop's token stands for the feed only, not the drain: replacing it with
// the queues' tails would change what the next trip and the loop's users wait
// for. The loop is left as it is.

// CHECK-LABEL: func.func @partial_token
// CHECK:       scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!air.async.token)
module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @partial_token(%A: memref<64x64xi32>, %C: memref<64x64xi32>, %n: index) {
    %0 = air.launch async () in () args(%a = %A, %c = %C, %nn = %n) : memref<64x64xi32>, memref<64x64xi32>, index {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c64 = arith.constant 64 : index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1 iter_args(%t = %t0) -> (!air.async.token) {
        %row = arith.muli %i, %c8 : index
        %p = air.channel.put async [%t] @In[] (%a[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        %g = air.channel.get async [%t] @Out[] (%c[%row, %c0] [%c8, %c64] [%c64, %c1]) : (memref<64x64xi32>)
        scf.yield %p : !air.async.token
      }
      air.wait_all [%r]
    }
    return
  }
}
