//===- air_channel_release_ring_held.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" -split-input-file | FileCheck %s

// A loop's body fills the channel's two buffers in turn, then holds a loop
// that does the same: the gets before the inner loop count on their own, so
// each buffer is released right after its last use, both before the inner
// loop and in it, and the DMA refills one while the core uses the other.
// CHECK-LABEL: aie.core
// CHECK: scf.for
// CHECK: func.call @use(%[[A:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: scf.for
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[A]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @held(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %t = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%t] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %o = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            scf.for %i = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// The same with two more gets after the inner loop: three groups, r0 r1 before
// the loop, the loop, r0 r1 after it. Every buffer is still released right
// after its last use.

// CHECK-LABEL: aie.core
// CHECK: scf.for
// CHECK: func.call @use(%[[A:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: scf.for
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[A]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: }
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[A]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @held_both_sides(%src: memref<1536xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1536xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1536 = arith.constant 1536 : index
        %l2 = memref.alloc() : memref<1536xi32, 1>
        scf.for %t = %c0 to %c1536 step %c256 {
          air.channel.put @to_core[] (%l2[%t] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1536xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %o = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            scf.for %i = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
            air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1536xi32, 1>
      }
    }
    return
  }
}

// -----

// Two channels, each filling two buffers in turn, with every call using one
// buffer of each: both buffers of a call are released right after it, before
// and inside the inner loop.

// CHECK-LABEL: aie.core
// CHECK: scf.for
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use2
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use2
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: scf.for
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use2
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use2
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})

module {
  air.channel @to_core_a [1, 1]
  air.channel @to_core_b [1, 1]
  func.func private @use2(memref<256xi32, 2>, memref<256xi32, 2>)
  func.func @held_two_channels(%src: memref<3072xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<3072xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c3072 = arith.constant 3072 : index
        %l2 = memref.alloc() : memref<3072xi32, 1>
        scf.for %t = %c0 to %c3072 step %c256 {
          air.channel.put @to_core_a[] (%l2[%t] [%c256] [%c1_0]) {id = 1 : i32} : (memref<3072xi32, 1>)
          air.channel.put @to_core_b[] (%l2[%t] [%c256] [%c1_0]) {id = 2 : i32} : (memref<3072xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          %q0 = memref.alloc() : memref<256xi32, 2>
          %q1 = memref.alloc() : memref<256xi32, 2>
          scf.for %o = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core_a[] (%r0[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core_b[] (%q0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            func.call @use2(%r0, %q0) : (memref<256xi32, 2>, memref<256xi32, 2>) -> ()
            air.channel.get @to_core_a[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core_b[] (%q1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use2(%r1, %q1) : (memref<256xi32, 2>, memref<256xi32, 2>) -> ()
            scf.for %i = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core_a[] (%r0[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
              air.channel.get @to_core_b[] (%q0[] [] []) {id = 8 : i32} : (memref<256xi32, 2>)
              func.call @use2(%r0, %q0) : (memref<256xi32, 2>, memref<256xi32, 2>) -> ()
              air.channel.get @to_core_a[] (%r1[] [] []) {id = 9 : i32} : (memref<256xi32, 2>)
              air.channel.get @to_core_b[] (%q1[] [] []) {id = 10 : i32} : (memref<256xi32, 2>)
              func.call @use2(%r1, %q1) : (memref<256xi32, 2>, memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
          memref.dealloc %q0 : memref<256xi32, 2>
          memref.dealloc %q1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<3072xi32, 1>
      }
    }
    return
  }
}

// -----

// The inner loop reads r0 before its own get into r0. r0's release is then not
// placed right after its last use in the outer body: both releases stay
// together in front of the inner loop.

// CHECK-LABEL: aie.core
// CHECK: scf.for
// CHECK: func.call @use(%[[A:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: func.call @use(%[[B:buf[0-9]+]])
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release, %{{.*}})
// CHECK-NEXT: scf.for
// CHECK-NEXT: func.call @use(%[[A]])

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @held_used_before_refill(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %t = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%t] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %o = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            scf.for %i = %c0_h to %c2_h step %c1_h {
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

