//===- reuse_herd_allocs.mlir ----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -transform-interpreter -split-input-file %s | FileCheck %s

// Temporaries of two loops that run one after the other share a buffer; two
// that are live at the same time do not.

// CHECK-LABEL: func.func @sequential_loops
// CHECK: air.herd
// CHECK: %[[A:.*]] = memref.alloc() : memref<16xf32, 2 : i32>
// CHECK-NOT: memref.alloc() : memref<16xf32, 2 : i32>
// CHECK: scf.for
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: scf.for
// CHECK: memref.store %{{.*}}, %[[A]]
func.func @sequential_loops() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %f = arith.constant 1.0 : f32
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %a[%i] : memref<16xf32, 2 : i32>
    }
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %b[%i] : memref<16xf32, 2 : i32>
    }
    memref.dealloc %a : memref<16xf32, 2 : i32>
    memref.dealloc %b : memref<16xf32, 2 : i32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// CHECK-LABEL: func.func @live_together
// CHECK: memref.alloc() : memref<16xf32, 2 : i32>
// CHECK: memref.alloc() : memref<16xf32, 2 : i32>
func.func @live_together() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %f = arith.constant 1.0 : f32
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %a[%i] : memref<16xf32, 2 : i32>
      %v = memref.load %a[%i] : memref<16xf32, 2 : i32>
      memref.store %v, %b[%i] : memref<16xf32, 2 : i32>
    }
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %b[%i] : memref<16xf32, 2 : i32>
      memref.store %v, %a[%i] : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Buffers that DMAs fill from the same source are shared. A buffer filled
// from another source, a buffer a DMA copies out of, and a buffer marked with
// `keep` are not.

// CHECK-LABEL: func.func @dma_sources
// CHECK: air.herd
// CHECK-COUNT-4: memref.alloc()
// CHECK-NOT: memref.alloc()
func.func @dma_sources(%in0: memref<64xf32>, %in1: memref<64xf32>, %out: memref<64xf32>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%i0=%in0, %i1=%in1, %o=%out) : memref<64xf32>, memref<64xf32>, memref<64xf32> {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %f = arith.constant 1.0 : f32
    // filled from %i0, in two loops one after the other: one buffer
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%a[] [] [], %i0[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %a[%i] : memref<16xf32, 2 : i32>
    }
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%b[] [] [], %i0[%c16] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %b[%i] : memref<16xf32, 2 : i32>
    }
    // filled from %i1: its own
    %c = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%c[] [] [], %i1[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %c[%i] : memref<16xf32, 2 : i32>
    }
    // sent: its own
    %d = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %d[%i] : memref<16xf32, 2 : i32>
    }
    air.dma_memcpy_nd (%o[%c0] [%c16] [%c1_h], %d[] [] []) : (memref<64xf32>, memref<16xf32, 2 : i32>)
    // kept: its own
    %e = memref.alloc() {state} : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %e[%i] : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h keep = "state" : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The same buffers with `across_sources`: the one filled from %i1 is shared
// with those filled from %i0 (the caller has each buffer filled through one
// channel in program order). The sent and the kept buffers are still not.

// CHECK-LABEL: func.func @dma_across_sources
// CHECK: air.herd
// CHECK-COUNT-3: memref.alloc()
// CHECK-NOT: memref.alloc()
func.func @dma_across_sources(%in0: memref<64xf32>, %in1: memref<64xf32>, %out: memref<64xf32>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%i0=%in0, %i1=%in1, %o=%out) : memref<64xf32>, memref<64xf32>, memref<64xf32> {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %f = arith.constant 1.0 : f32
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%a[] [] [], %i0[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %a[%i] : memref<16xf32, 2 : i32>
    }
    %c = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%c[] [] [], %i1[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %c[%i] : memref<16xf32, 2 : i32>
    }
    %d = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %d[%i] : memref<16xf32, 2 : i32>
    }
    air.dma_memcpy_nd (%o[%c0] [%c16] [%c1_h], %d[] [] []) : (memref<64xf32>, memref<16xf32, 2 : i32>)
    %e = memref.alloc() {state} : memref<16xf32, 2 : i32>
    scf.for %i = %c0 to %c16 step %c1_h {
      memref.store %f, %e[%i] : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h keep = "state" across_sources : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Two loops, each filling an A block and then a B block from its own
// matrices, with `across_sources`: A's buffers are shared, and B's, each
// fill with the same fill of the other loop (the first, the second). The
// second loop's B buffer is allocated before its A buffer; still it does not
// take the first loop's A buffer, which another channel fills.

// CHECK-LABEL: func.func @two_streams_two_loops
// CHECK: air.herd
// CHECK: %[[A:.*]] = memref.alloc() : memref<16xf32, 2 : i32>
// CHECK: %[[B:.*]] = memref.alloc() : memref<16xf32, 2 : i32>
// CHECK-NOT: memref.alloc()
// CHECK: air.dma_memcpy_nd (%[[A]][] [] []
// CHECK: air.dma_memcpy_nd (%[[B]][] [] []
// CHECK: air.dma_memcpy_nd (%[[A]][] [] []
// CHECK: air.dma_memcpy_nd (%[[B]][] [] []
func.func @two_streams_two_loops(%a0: memref<64xf32>, %b0: memref<64xf32>, %a1: memref<64xf32>, %b1: memref<64xf32>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%ia0=%a0, %ib0=%b0, %ia1=%a1, %ib1=%b1) : memref<64xf32>, memref<64xf32>, memref<64xf32>, memref<64xf32> {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %pa0 = memref.alloc() : memref<16xf32, 2 : i32>
    %pb0 = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %k = %c0 to %c2 step %c1_h {
      air.dma_memcpy_nd (%pa0[] [] [], %ia0[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
      air.dma_memcpy_nd (%pb0[] [] [], %ib0[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
      %v = memref.load %pa0[%c0] : memref<16xf32, 2 : i32>
      memref.store %v, %pb0[%c0] : memref<16xf32, 2 : i32>
    }
    %pb1 = memref.alloc() : memref<16xf32, 2 : i32>
    %pa1 = memref.alloc() : memref<16xf32, 2 : i32>
    scf.for %k = %c0 to %c2 step %c1_h {
      air.dma_memcpy_nd (%pa1[] [] [], %ia1[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
      air.dma_memcpy_nd (%pb1[] [] [], %ib1[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
      %v = memref.load %pa1[%c0] : memref<16xf32, 2 : i32>
      memref.store %v, %pb1[%c0] : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h across_sources : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Two views of the same argument, passed as separate herd operands, count as
// two sources, so the buffers they fill are not shared.

// CHECK-LABEL: func.func @two_views_one_argument
// CHECK: air.herd
// CHECK-COUNT-2: memref.alloc()
func.func @two_views_one_argument(%in: memref<64xf32>) {
  %c1 = arith.constant 1 : index
  %v0 = memref.subview %in[0] [32] [1] : memref<64xf32> to memref<32xf32, strided<[1]>>
  %v1 = memref.subview %in[32] [32] [1] : memref<64xf32> to memref<32xf32, strided<[1], offset: 32>>
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a0=%v0, %a1=%v1) : memref<32xf32, strided<[1]>>, memref<32xf32, strided<[1], offset: 32>> {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%a[] [] [], %a0[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<32xf32, strided<[1]>>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %a[%i] : memref<16xf32, 2 : i32>
    }
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%b[] [] [], %a1[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<32xf32, strided<[1], offset: 32>>)
    scf.for %i = %c0 to %c16 step %c1_h {
      %v = memref.load %b[%i] : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Allocated and freed inside two loops that run one after the other: the
// shared buffer is allocated at the start of the herd body and freed once at
// its end.

// CHECK-LABEL: func.func @freed_in_loops
// CHECK: air.herd
// CHECK-NEXT: %[[A:.*]] = memref.alloc() : memref<16xf32, 2 : i32>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: memref.dealloc %[[A]]
// CHECK-NEXT: }
func.func @freed_in_loops() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %f = arith.constant 1.0 : f32
    scf.for %i = %c0 to %c4 step %c1_h {
      %a = memref.alloc() : memref<16xf32, 2 : i32>
      memref.store %f, %a[%c0] : memref<16xf32, 2 : i32>
      memref.dealloc %a : memref<16xf32, 2 : i32>
    }
    scf.for %i = %c0 to %c4 step %c1_h {
      %b = memref.alloc() : memref<16xf32, 2 : i32>
      memref.store %f, %b[%c0] : memref<16xf32, 2 : i32>
      memref.dealloc %b : memref<16xf32, 2 : i32>
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Not shared: an allocation that a channel op fills, and two allocations of
// different types.

// CHECK-LABEL: func.func @not_shared
// CHECK: air.herd
// CHECK-COUNT-3: memref.alloc()
func.func @not_shared() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %f = arith.constant 1.0 : f32
    %ch = memref.alloc() : memref<16xf32, 2 : i32>
    air.channel.get @c[%x, %y] (%ch[] [] []) : (memref<16xf32, 2 : i32>)
    %i32 = memref.alloc() : memref<16xi32, 2 : i32>
    %z = arith.constant 0 : i32
    memref.store %z, %i32[%c0] : memref<16xi32, 2 : i32>
    %f32 = memref.alloc() : memref<16xf32, 2 : i32>
    memref.store %f, %f32[%c0] : memref<16xf32, 2 : i32>
  }
  return
}
air.channel @c [1, 1]

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The merged buffer keeps the largest alignment of its members.

// CHECK-LABEL: func.func @alignment
// CHECK: air.herd
// CHECK-NEXT: memref.alloc() alignment = 64 : memref<16xf32, 2 : i32>
// CHECK-NOT: memref.alloc
func.func @alignment() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %f = arith.constant 1.0 : f32
    %a = memref.alloc() alignment = 16 : memref<16xf32, 2 : i32>
    memref.store %f, %a[%c0] : memref<16xf32, 2 : i32>
    %b = memref.alloc() alignment = 64 : memref<16xf32, 2 : i32>
    memref.store %f, %b[%c0] : memref<16xf32, 2 : i32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A buffer that DMAs both fill and copy out of is not shared with a buffer
// only filled from the same source.

// CHECK-LABEL: func.func @filled_and_sent
// CHECK: air.herd
// CHECK-COUNT-2: memref.alloc()
func.func @filled_and_sent(%in: memref<64xf32>, %out: memref<64xf32>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%i=%in, %o=%out) : memref<64xf32>, memref<64xf32> {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %a = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%a[] [] [], %i[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    air.dma_memcpy_nd (%o[%c0] [%c16] [%c1_h], %a[] [] []) : (memref<64xf32>, memref<16xf32, 2 : i32>)
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    air.dma_memcpy_nd (%b[] [] [], %i[%c16] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    %v = memref.load %b[%c0] : memref<16xf32, 2 : i32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Not shared, though their uses come one after the other in the body: an
// allocation an `scf.if` yields, one passed into a loop's iter_args, and two
// used by asynchronous DMAs, which may still run when the next op starts.

// CHECK-LABEL: func.func @uses_not_seen_in_order
// CHECK: air.herd
// CHECK-COUNT-5: memref.alloc()
func.func @uses_not_seen_in_order(%in: memref<64xf32>, %c: i1) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%i=%in, %cond=%c) : memref<64xf32>, i1 {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %f = arith.constant 1.0 : f32
    %y0 = scf.if %cond -> (memref<16xf32, 2 : i32>) {
      %a = memref.alloc() : memref<16xf32, 2 : i32>
      scf.yield %a : memref<16xf32, 2 : i32>
    } else {
      %a2 = memref.alloc() : memref<16xf32, 2 : i32>
      scf.yield %a2 : memref<16xf32, 2 : i32>
    }
    memref.store %f, %y0[%c0] : memref<16xf32, 2 : i32>
    %b = memref.alloc() : memref<16xf32, 2 : i32>
    %r = scf.for %k = %c0 to %c4 step %c1_h iter_args(%it = %b) -> (memref<16xf32, 2 : i32>) {
      scf.yield %it : memref<16xf32, 2 : i32>
    }
    memref.store %f, %r[%c0] : memref<16xf32, 2 : i32>
    %d = memref.alloc() : memref<16xf32, 2 : i32>
    %t0 = air.dma_memcpy_nd async (%d[] [] [], %i[%c0] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
    %e = memref.alloc() : memref<16xf32, 2 : i32>
    %t1 = air.dma_memcpy_nd async (%e[] [] [], %i[%c16] [%c16] [%c1_h]) : (memref<16xf32, 2 : i32>, memref<64xf32>)
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Temporaries allocated in an `scf.parallel` belong to its iterations, which
// may run at the same time; they stay where they are.

// CHECK-LABEL: func.func @in_parallel_loop
// CHECK: air.herd
// CHECK: scf.parallel
// CHECK-COUNT-2: memref.alloc()
func.func @in_parallel_loop() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %c0 = arith.constant 0 : index
    %c1_h = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %f = arith.constant 1.0 : f32
    scf.parallel (%p) = (%c0) to (%c4) step (%c1_h) {
      %a = memref.alloc() : memref<16xf32, 2 : i32>
      memref.store %f, %a[%c0] : memref<16xf32, 2 : i32>
      %b = memref.alloc() : memref<16xf32, 2 : i32>
      memref.store %f, %b[%c0] : memref<16xf32, 2 : i32>
      scf.reduce
    }
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %h = transform.structured.match ops{["air.herd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.reuse_herd_allocs %h : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
