//===- unroll_repeated_get.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A core receives three rounds into one buffer and keeps none of them (they
// are padding): the core takes each round, so all three gets remain, not one.

// CHECK-LABEL: @repeated_get
// CHECK:       air.herd
// CHECK-COUNT-3: air.channel.get async {{.*}} @chan_rounds
// CHECK-NOT:   air.channel.get async {{.*}} @chan_rounds

module {
  air.channel @chan_rounds [1]
  func.func @repeated_get(%arg0: memref<1536xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<1536xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c3 = arith.constant 3 : index
      %p = air.channel.put async @chan_rounds[] (%a[%c0, %c0] [%c3, %c512] [%c512, %c1]) {id = 1 : i32} : (memref<1536xbf16>)
      %1 = air.segment @seg async {
        %c1_s = arith.constant 1 : index
        %2 = air.herd @core async tile (%tx, %ty) in (%sx = %c1_s, %sy = %c1_s) {
          %c0_0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c3_0 = arith.constant 3 : index
          %t0, %buf = air.execute -> (memref<512xbf16, 2 : i32>) {
            %alloc = memref.alloc() : memref<512xbf16, 2 : i32>
            air.execute_terminator %alloc : memref<512xbf16, 2 : i32>
          }
          %t = scf.for %iv = %c0_0 to %c3_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
            %g = air.channel.get async [%arg] @chan_rounds[] (%buf[] [] []) {id = 2 : i32} : (memref<512xbf16, 2 : i32>)
            scf.yield %g : !air.async.token
          }
          %t1 = air.execute [%t] {
            memref.dealloc %buf : memref<512xbf16, 2 : i32>
          }
        }
      }
    }
    return
  }
}

// -----

// A memtile's DMA repeats its descriptor however many rounds arrive, so the
// same loop at L2 still folds into one get, which keeps the count of rounds it
// receives as its air.refeed_count.

// CHECK-LABEL: @repeated_get_l2
// CHECK:       air.segment
// CHECK-NOT:   scf.for
// CHECK:       air.channel.get async {{.*}} @chan_rounds_l2{{.*}}air.refeed_count = 3
// CHECK-NOT:   air.channel.get async {{.*}} @chan_rounds_l2

module {
  air.channel @chan_rounds_l2 [1]
  func.func @repeated_get_l2(%arg0: memref<1536xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<1536xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c3 = arith.constant 3 : index
      %p = air.channel.put async @chan_rounds_l2[] (%a[%c0, %c0] [%c3, %c512] [%c512, %c1]) {id = 1 : i32} : (memref<1536xbf16>)
      %1 = air.segment @seg async {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c3_0 = arith.constant 3 : index
        %t0, %buf = air.execute -> (memref<512xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<512xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<512xbf16, 1 : i32>
        }
        %t = scf.for %iv = %c0_0 to %c3_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %g = air.channel.get async [%arg] @chan_rounds_l2[] (%buf[] [] []) {id = 2 : i32} : (memref<512xbf16, 1 : i32>)
          scf.yield %g : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<512xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// The loop the get does not depend on is inside one that moves its
// destination: rounds land in slot 0, 0, 0, then 1, 1, 1. Folded, the moving
// loop would become a dimension and a repeat around it would land them in 0,
// 1, 0, 1, ...; unrolled, two gets with a count each would form one
// descriptor chain, which the memtile runs as 0, 1, 0, 1, ... too. So no count
// is kept: both loops are unrolled, one get per round, in order.

// CHECK-LABEL: @repeat_inside_moving_loop
// CHECK-COUNT-3: air.channel.get async {{.*}} @chan_moving[] (%{{.*}}[%c0{{.*}}] [%c512{{.*}}]
// CHECK-COUNT-3: air.channel.get async {{.*}} @chan_moving[] (%{{.*}}[%c512{{.*}}] [%c512{{.*}}]
// CHECK-NOT:   air.refeed_count
// CHECK:       return

module {
  air.channel @chan_moving [1]
  func.func @repeat_inside_moving_loop(%arg0: memref<3072xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<3072xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %c6 = arith.constant 6 : index
      %p = air.channel.put async @chan_moving[] (%a[%c0, %c0] [%c6, %c512] [%c512, %c1]) {id = 1 : i32} : (memref<3072xbf16>)
      %1 = air.segment @seg async {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c3_0 = arith.constant 3 : index
        %c512_0 = arith.constant 512 : index
        %t0, %buf = air.execute -> (memref<1024xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1024xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1024xbf16, 1 : i32>
        }
        %t = scf.for %slot = %c0_0 to %c2_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %off = arith.muli %slot, %c512_0 : index
          %t2 = scf.for %r = %c0_0 to %c3_0 step %c1_0 iter_args(%arg2 = %arg) -> (!air.async.token) {
            %g = air.channel.get async [%arg2] @chan_moving[] (%buf[%off] [%c512_0] [%c1_0]) {id = 2 : i32} : (memref<1024xbf16, 1 : i32>)
            scf.yield %g : !air.async.token
          }
          scf.yield %t2 : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1024xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// Two loops of 65536 rounds each: 2^32 rounds do not fit the 32-bit count, so
// the outer loop is not folded, and the get keeps the inner loop's rounds.

// CHECK-LABEL: @count_past_32_bits
// CHECK:       scf.for
// CHECK:       air.channel.get async {{.*}} @chan_many{{.*}}air.refeed_count = 65536 : i32
// CHECK:       return

module {
  air.channel @chan_many [1]
  func.func @count_past_32_bits() {
    %0 = air.launch async () in () {
      %1 = air.segment @seg async {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c65536 = arith.constant 65536 : index
        %t0, %buf = air.execute -> (memref<16xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<16xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<16xbf16, 1 : i32>
        }
        %t = scf.for %i = %c0_0 to %c65536 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %t2 = scf.for %j = %c0_0 to %c65536 step %c1_0 iter_args(%arg2 = %arg) -> (!air.async.token) {
            %g = air.channel.get async [%arg2] @chan_many[] (%buf[] [] []) {id = 2 : i32} : (memref<16xbf16, 1 : i32>)
            scf.yield %g : !air.async.token
          }
          scf.yield %t2 : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<16xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// A get into an L3 buffer: not a memtile's descriptor, so no count is kept.

// CHECK-LABEL: @l3_get
// CHECK:       air.channel.get async {{.*}} @chan_l3
// CHECK-NOT:   air.refeed_count
// CHECK:       return

module {
  air.channel @chan_l3 [1]
  func.func @l3_get(%arg0: memref<512xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<512xbf16> {
      %1 = air.segment @seg async args(%sa = %a) : memref<512xbf16> {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c3_0 = arith.constant 3 : index
        %t0 = air.wait_all async
        %t = scf.for %iv = %c0_0 to %c3_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %g = air.channel.get async [%arg] @chan_l3[] (%sa[] [] []) {id = 2 : i32} : (memref<512xbf16>)
          scf.yield %g : !air.async.token
        }
      }
    }
    return
  }
}

// -----

// A get that already counts one round, in a loop that moves its destination:
// one round cannot be reordered, so the loop folds into a dimension as usual.

// CHECK-LABEL: @count_one_in_moving_loop
// CHECK-NOT:   scf.for
// CHECK:       air.channel.get async {{.*}} @chan_one
// CHECK-NOT:   air.channel.get
// CHECK:       return

module {
  air.channel @chan_one [1]
  func.func @count_one_in_moving_loop() {
    %0 = air.launch async () in () {
      %1 = air.segment @seg async {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c512_0 = arith.constant 512 : index
        %t0, %buf = air.execute -> (memref<1024xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1024xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1024xbf16, 1 : i32>
        }
        %t = scf.for %i = %c0_0 to %c2_0 step %c1_0 iter_args(%arg = %t0) -> (!air.async.token) {
          %off = arith.muli %i, %c512_0 : index
          %g = air.channel.get async [%arg] @chan_one[] (%buf[%off] [%c512_0] [%c1_0]) {id = 2 : i32, air.refeed_count = 1 : i32} : (memref<1024xbf16, 1 : i32>)
          scf.yield %g : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1024xbf16, 1 : i32>
        }
      }
    }
    return
  }
}
