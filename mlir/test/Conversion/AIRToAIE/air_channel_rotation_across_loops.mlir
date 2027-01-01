//===- air_channel_rotation_across_loops.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" -split-input-file | FileCheck %s

// A core fills two buffers in turn from one channel: per trip of its outer
// loop, a first transfer into r0, then two in a loop, one more, two more in a
// second loop -- ten, r0 r1 r0 r1 ... The loops take the buffers in different
// orders (r1 r0, then r0 r1), but the channel always takes them in one turn:
// one circular chain of two descriptors, not a task per loop and trip.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[R0:buf[0-9]+]] : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%[[R1:buf[0-9]+]] : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @turns(%src: memref<2560xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2560xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c2560 = arith.constant 2560 : index
        %l2 = memref.alloc() : memref<2560xi32, 1>
        scf.for %t = %c0 to %c4 step %c1_0 {
          scf.for %i = %c0 to %c2560 step %c256 {
            air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2560xi32, 1>)
          }
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c4_h = arith.constant 4 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %t = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            scf.for %j = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            }
            air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            scf.for %j = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2560xi32, 1>
      }
    }
    return
  }
}

// -----

// The same loops, but the first transfer of a trip fills r0 and so does the
// one after it: r0 r0 r1 r0 r1 r1 r0 r1 r0 r1 is no turn of two buffers. Each
// loop stays a task of its own.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: repeat_count = 1

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @no_turn(%src: memref<2560xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2560xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c2560 = arith.constant 2560 : index
        %l2 = memref.alloc() : memref<2560xi32, 1>
        scf.for %i = %c0 to %c2560 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2560xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
          func.call @use(%r0) : (memref<256xi32, 2>) -> ()
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
          func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2560xi32, 1>
      }
    }
    return
  }
}

// -----

// Three buffers: r0, then a loop of r1 r2 r0, then r1 r2. Nine transfers a
// trip, three turns of r0 r1 r2, but the loop starts the turn at r1: one
// circular chain of three descriptors.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[C0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[C0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[C1:bb[0-9]+]]
// CHECK: ^[[C1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[C2:bb[0-9]+]]
// CHECK: ^[[C2]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[C0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @three(%src: memref<2304xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2304xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c2304 = arith.constant 2304 : index
        %l2 = memref.alloc() : memref<2304xi32, 1>
        scf.for %t = %c0 to %c4 step %c1_0 {
          scf.for %i = %c0 to %c2304 step %c256 {
            air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2304xi32, 1>)
          }
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c4_h = arith.constant 4 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          %r2 = memref.alloc() : memref<256xi32, 2>
          scf.for %t = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            scf.for %j = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r2[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r2) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r0[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            }
            air.channel.get @to_core[] (%r1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r2[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            func.call @use(%r2) : (memref<256xi32, 2>) -> ()
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
          memref.dealloc %r2 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2304xi32, 1>
      }
    }
    return
  }
}

// -----

// The first case with affine.for inner loops: the same single chain.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @turns_affine(%src: memref<2560xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2560xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c2560 = arith.constant 2560 : index
        %l2 = memref.alloc() : memref<2560xi32, 1>
        scf.for %t = %c0 to %c4 step %c1_0 {
          scf.for %i = %c0 to %c2560 step %c256 {
            air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2560xi32, 1>)
          }
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c4_h = arith.constant 4 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %t = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            affine.for %j = 0 to 2 {
              air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            }
            air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            affine.for %j = 0 to 2 {
              air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2560xi32, 1>
      }
    }
    return
  }
}


// -----

// The first case inside an outer loop with a run-time trip count. Each trip
// takes whole turns, so the trip count does not matter: still one chain.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @turns_runtime(%src: memref<2560xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2560xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c2560 = arith.constant 2560 : index
        %l2 = memref.alloc() : memref<2560xi32, 1>
        scf.for %t = %c0 to %c4 step %c1_0 {
          scf.for %i = %c0 to %c2560 step %c256 {
            air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2560xi32, 1>)
          }
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c4_h = arith.constant 4 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          %cnt = memref.alloc() : memref<1xindex, 2>
          %n = memref.load %cnt[%c0_h] : memref<1xindex, 2>
          scf.for %t = %c0_h to %n step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            scf.for %j = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            }
            air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            scf.for %j = %c0_h to %c2_h step %c1_h {
              air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
              func.call @use(%r0) : (memref<256xi32, 2>) -> ()
              air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
              func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            }
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2560xi32, 1>
      }
    }
    return
  }
}


// -----

// The first case with no loop around the transfers in the core: r0, then two
// trips of r1 r0, r1, then two trips of r0 r1, at the top of the core body.
// Still one chain.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @turns_in_core_body(%src: memref<2560xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<2560xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %cn = arith.constant 2560 : index
        %l2 = memref.alloc() : memref<2560xi32, 1>
        scf.for %i = %c0 to %cn step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<2560xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
          func.call @use(%r0) : (memref<256xi32, 2>) -> ()
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
          }
          air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
          func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<2560xi32, 1>
      }
    }
    return
  }
}

// -----

// Two loops side by side at the top of the core body, each taking r0 then r1
// (two and four transfers a trip): one chain.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[B0]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B1:bb[0-9]+]]
// CHECK: ^[[B1]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<256xi32, 2>
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[B0]]

module {
  air.channel @to_core [1, 1]
  func.func private @use(memref<256xi32, 2>)
  func.func @loops_in_core_body(%src: memref<3072xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<3072xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %cn = arith.constant 3072 : index
        %l2 = memref.alloc() : memref<3072xi32, 1>
        scf.for %i = %c0 to %cn step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<3072xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %r0 = memref.alloc() : memref<256xi32, 2>
          %r1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.get @to_core[] (%r0[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r0[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            func.call @use(%r0) : (memref<256xi32, 2>) -> ()
            air.channel.get @to_core[] (%r1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            func.call @use(%r1) : (memref<256xi32, 2>) -> ()
          }
          memref.dealloc %r0 : memref<256xi32, 2>
          memref.dealloc %r1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<3072xi32, 1>
      }
    }
    return
  }
}
