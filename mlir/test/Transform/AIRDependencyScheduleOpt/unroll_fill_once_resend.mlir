//===- unroll_fill_once_resend.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-opt-memtile-dma-bds="device=npu2" -split-input-file | FileCheck %s

// A buffer filled once per launch iteration and re-sent 16 times (a B-stationary
// GEMM tile): the redundant-repeat loop unrolls so the memtile lock counts the 16
// re-sends.

// CHECK-LABEL: @unroll_fill_once_resend
// CHECK:       air.channel.get async {{.*}} @chan_fill_in
// CHECK-NOT:   scf.for
// CHECK-COUNT-16: air.channel.put async {{.*}} @chan_fill_out
// CHECK-NOT:   air.channel.put async {{.*}} @chan_fill_out

module {
  air.channel @chan_fill_in [1]
  air.channel @chan_fill_out [1]
  func.func @unroll_fill_once_resend(%arg0: memref<768x96xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<768x96xbf16> {
      %p = air.channel.put async @chan_fill_in[] (%a[] [] []) {id = 1 : i32} : (memref<768x96xbf16>)
      %1 = air.segment @seg_fill async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c12 = arith.constant 12 : index
        %c16 = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c96 = arith.constant 96 : index
        %c6144 = arith.constant 6144 : index
        %t0, %buf = air.execute -> (memref<1x1x768x96xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1x1x768x96xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1x1x768x96xbf16, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_fill_in[] (%buf[] [] []) {id = 2 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
        %t = scf.for %iv = %c0 to %c16 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_fill_out[] (%buf[%c0, %c0, %c0, %c0] [%c12, %c12, %c64, %c8] [%c6144, %c8, %c96, %c1]) {id = 3 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1x1x768x96xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// The same loop when the producer refills the buffer every iteration: one fill
// per send, so the loop stays rolled.

// CHECK-LABEL: @refill_per_iter_preserved
// CHECK:       scf.for
// CHECK:         air.channel.put async {{.*}} @chan_refill_out
// CHECK-NOT:     air.channel.put async {{.*}} @chan_refill_out
// CHECK:         scf.yield

module {
  air.channel @chan_refill_in [1]
  air.channel @chan_refill_out [1]
  func.func @refill_per_iter_preserved(%arg0: memref<768x96xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<768x96xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %w = air.wait_all async
      %pl = scf.for %iv = %c0 to %c16 step %c1 iter_args(%arg = %w) -> (!air.async.token) {
        %p = air.channel.put async [%arg] @chan_refill_in[] (%a[] [] []) {id = 1 : i32} : (memref<768x96xbf16>)
        scf.yield %p : !air.async.token
      }
      %1 = air.segment @seg_refill async {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c12 = arith.constant 12 : index
        %c16_s = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c96 = arith.constant 96 : index
        %c6144 = arith.constant 6144 : index
        %t0, %buf = air.execute -> (memref<1x1x768x96xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1x1x768x96xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1x1x768x96xbf16, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_refill_in[] (%buf[] [] []) {id = 2 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
        %t = scf.for %iv = %c0_s to %c16_s step %c1_s iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_refill_out[] (%buf[%c0_s, %c0_s, %c0_s, %c0_s] [%c12, %c12, %c64, %c8] [%c6144, %c8, %c96, %c1_s]) {id = 3 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1x1x768x96xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// A producer refilling the buffer from an affine.for counts as 16 fills: stays rolled.

// CHECK-LABEL: @refill_affine_preserved
// CHECK:       scf.for
// CHECK:         air.channel.put async {{.*}} @aff_out
// CHECK-NOT:     air.channel.put async {{.*}} @aff_out
// CHECK:         scf.yield

module {
  air.channel @aff_in [1]
  air.channel @aff_out [1]
  func.func @refill_affine_preserved(%arg0: memref<768x96xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<768x96xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %w = air.wait_all async
      %pl = affine.for %iv = 0 to 16 iter_args(%arg = %w) -> (!air.async.token) {
        %p = air.channel.put async [%arg] @aff_in[] (%a[] [] []) {id = 1 : i32} : (memref<768x96xbf16>)
        affine.yield %p : !air.async.token
      }
      %1 = air.segment @seg_aff async {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c12 = arith.constant 12 : index
        %c16_s = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c96 = arith.constant 96 : index
        %c6144 = arith.constant 6144 : index
        %t0, %buf = air.execute -> (memref<1x1x768x96xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1x1x768x96xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1x1x768x96xbf16, 1 : i32>
        }
        %g = air.channel.get async [%t0] @aff_in[] (%buf[] [] []) {id = 2 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
        %t = scf.for %iv = %c0_s to %c16_s step %c1_s iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @aff_out[] (%buf[%c0_s, %c0_s, %c0_s, %c0_s] [%c12, %c12, %c64, %c8] [%c6144, %c8, %c96, %c1_s]) {id = 3 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1x1x768x96xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// Two puts into the same channel element are two fills, even when each runs once: stays rolled.

// CHECK-LABEL: @refill_unrolled_producer_preserved
// CHECK:       scf.for
// CHECK:         air.channel.put async {{.*}} @unr_out
// CHECK-NOT:     air.channel.put async {{.*}} @unr_out
// CHECK:         scf.yield

module {
  air.channel @unr_in [1]
  air.channel @unr_out [1]
  func.func @refill_unrolled_producer_preserved(%arg0: memref<768x96xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<768x96xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %p0 = air.channel.put async @unr_in[] (%a[] [] []) {id = 1 : i32} : (memref<768x96xbf16>)
      %p1 = air.channel.put async [%p0] @unr_in[] (%a[] [] []) {id = 4 : i32} : (memref<768x96xbf16>)
      %1 = air.segment @seg_unr async {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c12 = arith.constant 12 : index
        %c16_s = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c96 = arith.constant 96 : index
        %c6144 = arith.constant 6144 : index
        %t0, %buf = air.execute -> (memref<1x1x768x96xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1x1x768x96xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1x1x768x96xbf16, 1 : i32>
        }
        %g = air.channel.get async [%t0] @unr_in[] (%buf[] [] []) {id = 2 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
        %t = scf.for %iv = %c0_s to %c16_s step %c1_s iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @unr_out[] (%buf[%c0_s, %c0_s, %c0_s, %c0_s] [%c12, %c12, %c64, %c8] [%c6144, %c8, %c96, %c1_s]) {id = 3 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%t] {
          memref.dealloc %buf : memref<1x1x768x96xbf16, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// Fill once, freed by a plain memref.dealloc: still unrolls.

// CHECK-LABEL: @unroll_fill_once_direct_dealloc
// CHECK-NOT:   scf.for
// CHECK-COUNT-16: air.channel.put async {{.*}} @dir_out
// CHECK-NOT:   air.channel.put async {{.*}} @dir_out

module {
  air.channel @dir_in [1]
  air.channel @dir_out [1]
  func.func @unroll_fill_once_direct_dealloc(%arg0: memref<768x96xbf16>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<768x96xbf16> {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %p = air.channel.put async @dir_in[] (%a[] [] []) {id = 1 : i32} : (memref<768x96xbf16>)
      %1 = air.segment @seg_dir async {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c12 = arith.constant 12 : index
        %c16_s = arith.constant 16 : index
        %c64 = arith.constant 64 : index
        %c96 = arith.constant 96 : index
        %c6144 = arith.constant 6144 : index
        %t0, %buf = air.execute -> (memref<1x1x768x96xbf16, 1 : i32>) {
          %alloc = memref.alloc() : memref<1x1x768x96xbf16, 1 : i32>
          air.execute_terminator %alloc : memref<1x1x768x96xbf16, 1 : i32>
        }
        %g = air.channel.get async [%t0] @dir_in[] (%buf[] [] []) {id = 2 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
        %t = scf.for %iv = %c0_s to %c16_s step %c1_s iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @dir_out[] (%buf[%c0_s, %c0_s, %c0_s, %c0_s] [%c12, %c12, %c64, %c8] [%c6144, %c8, %c96, %c1_s]) {id = 3 : i32} : (memref<1x1x768x96xbf16, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        air.wait_all [%t]
        memref.dealloc %buf : memref<1x1x768x96xbf16, 1 : i32>
      }
    }
    return
  }
}

// -----

// Two re-feed loops of one buffer on one channel, kept by air-annotate-refeed
// (they share the endpoint), the buffer counting their 5 sends a fill: they
// stay rolled, so air-to-aie makes each one task repeating its BD rather than
// a BD a trip.

// CHECK-LABEL: @refed_siblings_rolled
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_cls_out[] (%{{.*}}[%c0] [%c128] [%c1])
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_cls_out[] (%{{.*}}[] [] [])

module {
  air.channel @chan_cls_in [1]
  air.channel @chan_cls_out [1]
  func.func @refed_siblings_rolled(%arg0: memref<4x64xi32>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<4x64xi32> {
      %p = air.channel.put async @chan_cls_in[] (%a[] [] []) {id = 1 : i32} : (memref<4x64xi32>)
      %1 = air.segment @seg_cls async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<4x64xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.refeed_count = 5 : i32} : memref<4x64xi32, 1 : i32>
          air.execute_terminator %alloc : memref<4x64xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_cls_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4x64xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_cls_out[] (%buf[%c0, %c0] [%c2, %c64] [%c64, %c1]) {id = 3 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %tb = scf.for %iv = %c0 to %c3 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_cls_out[] (%buf[] [] []) {id = 4 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%tb] {
          memref.dealloc %buf : memref<4x64xi32, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// The same, the buffer filled in two transfers (its halves): not filled once
// as isFilledOncePerLaunchIteration sees it, but its count still needs every
// send, so the zero-stride fold keeps the loops too.

// CHECK-LABEL: @refed_siblings_two_fills
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_cls2_out[] (%{{.*}}[%c0{{.*}}] [%c128] [%c1{{.*}}])
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_cls2_out[] (%{{.*}}[] [] [])

module {
  air.channel @chan_cls2_in [1]
  air.channel @chan_cls2_out [1]
  func.func @refed_siblings_two_fills(%arg0: memref<4x64xi32>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<4x64xi32> {
      %c0_l = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c2_l = arith.constant 2 : index
      %c64_l = arith.constant 64 : index
      %p = air.channel.put async @chan_cls2_in[] (%a[%c0_l, %c0_l] [%c2_l, %c64_l] [%c64_l, %c1_l]) {id = 1 : i32} : (memref<4x64xi32>)
      %p2 = air.channel.put async @chan_cls2_in[] (%a[%c2_l, %c0_l] [%c2_l, %c64_l] [%c64_l, %c1_l]) {id = 6 : i32} : (memref<4x64xi32>)
      %1 = air.segment @seg_cls2 async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<4x64xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.refeed_count = 5 : i32} : memref<4x64xi32, 1 : i32>
          air.execute_terminator %alloc : memref<4x64xi32, 1 : i32>
        }
        %g0 = air.channel.get async [%t0] @chan_cls2_in[] (%buf[%c0, %c0] [%c2, %c64] [%c64, %c1]) {id = 2 : i32} : (memref<4x64xi32, 1 : i32>)
        %g = air.channel.get async [%g0] @chan_cls2_in[] (%buf[%c2, %c0] [%c2, %c64] [%c64, %c1]) {id = 5 : i32} : (memref<4x64xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_cls2_out[] (%buf[%c0, %c0] [%c2, %c64] [%c64, %c1]) {id = 3 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %tb = scf.for %iv = %c0 to %c3 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_cls2_out[] (%buf[] [] []) {id = 4 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%tb] {
          memref.dealloc %buf : memref<4x64xi32, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// The sibling case with the second loop sending a view of the buffer: the
// count is found on the buffer behind the view, and the loops stay rolled.
// CHECK-LABEL: @refed_view_rolled
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_v_out[]
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_v_out[]

module {
  air.channel @chan_v_in [1]
  air.channel @chan_v_out [1]
  func.func @refed_view_rolled(%arg0: memref<4x64xi32>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<4x64xi32> {
      %p = air.channel.put async @chan_v_in[] (%a[] [] []) {id = 1 : i32} : (memref<4x64xi32>)
      %1 = air.segment @seg_cls async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<4x64xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.refeed_count = 5 : i32} : memref<4x64xi32, 1 : i32>
          air.execute_terminator %alloc : memref<4x64xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_v_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4x64xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_v_out[] (%buf[%c0, %c0] [%c2, %c64] [%c64, %c1]) {id = 3 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %view = memref.subview %buf[0, 0] [4, 64] [1, 1] : memref<4x64xi32, 1 : i32> to memref<4x64xi32, strided<[64, 1]>, 1 : i32>
        %tb = scf.for %iv = %c0 to %c3 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_v_out[] (%view[] [] []) {id = 4 : i32} : (memref<4x64xi32, strided<[64, 1]>, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%tb] {
          memref.dealloc %buf : memref<4x64xi32, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// A send whose size changes with the loop is not one repeated BD: unrolled.
// CHECK-LABEL: @refed_varying_size_unrolled
// CHECK:       air.channel.put async {{.*}} @chan_s_out[] (%{{.*}}[%c0] [%c64] [%c1])
// CHECK-NEXT:  air.channel.put async {{.*}} @chan_s_out[] (%{{.*}}[%c0] [%c128] [%c1])
// CHECK-NEXT:  scf.for

module {
  air.channel @chan_s_in [1]
  air.channel @chan_s_out [1]
  func.func @refed_varying_size_unrolled(%arg0: memref<4x64xi32>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<4x64xi32> {
      %p = air.channel.put async @chan_s_in[] (%a[] [] []) {id = 1 : i32} : (memref<4x64xi32>)
      %1 = air.segment @seg_cls async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<4x64xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.refeed_count = 5 : i32} : memref<4x64xi32, 1 : i32>
          air.execute_terminator %alloc : memref<4x64xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_s_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4x64xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %rows = arith.addi %iv, %c1 : index
          %q = air.channel.put async [%arg] @chan_s_out[] (%buf[%c0, %c0] [%rows, %c64] [%c64, %c1]) {id = 3 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %tb = scf.for %iv = %c0 to %c3 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_s_out[] (%buf[] [] []) {id = 4 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%tb] {
          memref.dealloc %buf : memref<4x64xi32, 1 : i32>
        }
      }
    }
    return
  }
}

// -----

// Two loops of the same trips sending slices of one counted buffer on one
// channel: both rolled, their sends would fold into one task taking them in
// turn (A, B, A, B). One of them is unrolled, so the two keep different counts
// and go out A, A, B, B (refeed_equal_trip_siblings.mlir in AIRToAIE).
// CHECK-LABEL: @refed_equal_trip_siblings_unrolled
// CHECK:       scf.for
// CHECK-NEXT:    air.channel.put async {{.*}} @chan_e_out[] (%{{.*}}[%c0] [%c128] [%c1])
// CHECK:       scf.yield
// CHECK-NEXT:  }
// CHECK-NEXT:  air.channel.put async {{.*}} @chan_e_out[] (%{{.*}}[] [] [])
// CHECK-NEXT:  air.channel.put async {{.*}} @chan_e_out[] (%{{.*}}[] [] [])

module {
  air.channel @chan_e_in [1]
  air.channel @chan_e_out [1]
  func.func @refed_equal_trip_siblings_unrolled(%arg0: memref<4x64xi32>) {
    %0 = air.launch async () in () args(%a = %arg0) : memref<4x64xi32> {
      %p = air.channel.put async @chan_e_in[] (%a[] [] []) {id = 1 : i32} : (memref<4x64xi32>)
      %1 = air.segment @seg_cls async {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %t0, %buf = air.execute -> (memref<4x64xi32, 1 : i32>) {
          %alloc = memref.alloc() {air.refeed_count = 4 : i32} : memref<4x64xi32, 1 : i32>
          air.execute_terminator %alloc : memref<4x64xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @chan_e_in[] (%buf[] [] []) {id = 2 : i32} : (memref<4x64xi32, 1 : i32>)
        %ta = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %g) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_e_out[] (%buf[%c0, %c0] [%c2, %c64] [%c64, %c1]) {id = 3 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %tb = scf.for %iv = %c0 to %c2 step %c1 iter_args(%arg = %ta) -> (!air.async.token) {
          %q = air.channel.put async [%arg] @chan_e_out[] (%buf[] [] []) {id = 4 : i32} : (memref<4x64xi32, 1 : i32>)
          scf.yield %q : !air.async.token
        }
        %t1 = air.execute [%tb] {
          memref.dealloc %buf : memref<4x64xi32, 1 : i32>
        }
      }
    }
    return
  }
}
