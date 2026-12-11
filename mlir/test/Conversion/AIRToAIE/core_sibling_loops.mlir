//===- core_sibling_loops.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" -split-input-file | FileCheck %s
// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2 emit-while-loop=true" -split-input-file | FileCheck %s --check-prefix=LOOP

// A core's passes over a row: loops one after the other on one channel, the
// second filling a buffer of the first again. Each loop is a task of its own,
// and the second keeps both its transfers: [a] x4, then [b, a] x4 -- not
// [a, b] x4, nor the first loop's transfer folded onto the second's.

// CHECK-LABEL: aie.device(npu2)
// CHECK: %[[A:.*]] = aie.buffer(%{{.*}}) {sym_name = "buf1"}
// CHECK: %[[B:.*]] = aie.buffer(%{{.*}}) {sym_name = "buf0"}
// CHECK: aie.mem
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)
// CHECK: aie.dma_bd(%[[A]]
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)
// CHECK: aie.dma_bd(%[[B]]
// CHECK: aie.dma_bd(%[[A]]

// A looping core runs its body again in the next dispatch: its chains are
// circular, each loop's transfers unrolled in program order.

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.mem
// LOOP: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}})
// LOOP-COUNT-4: aie.dma_bd(%buf1
// LOOP: aie.dma_bd(%buf0
// LOOP: aie.dma_bd(%buf1
// LOOP: aie.dma_bd(%buf0
// LOOP: aie.dma_bd(%buf1
// LOOP: aie.dma_bd(%buf0
// LOOP: aie.dma_bd(%buf1
// LOOP: aie.dma_bd(%buf0
// LOOP: aie.dma_bd(%buf1
// LOOP: } {{{.*}}air.loops

module {
  air.channel @in [1, 1]
  air.channel @to_core [1, 1]
  func.func @passes(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 3 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%b1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%a1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Two passes over a row: [b, a] x4, then [c, b, a] x4. The buffers the second
// pass alone fills (c) take no part in a and b's rotation: the first pass
// would let a shared lock's credits refill c's slot before c was read. a and
// b, filled together in both passes, share one counting lock.

// CHECK-LABEL: aie.device(npu2)
// CHECK-DAG: aie.lock(%{{.*}}, {{.*}}) {init = 2 : i32}
// CHECK-DAG: aie.lock(%{{.*}}, {{.*}}) {init = 1 : i32}
// CHECK-NOT: init = 3

// Unrolled, the looping core's chains would take more BDs than the tile has:
// they serve one dispatch, as finite tasks.

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)

module {
  air.channel @in [1, 1]
  air.channel @to_core [1, 1]
  func.func @rotation(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 3 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 9 : i32} : (memref<1024xi32, 1>)
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 10 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%b1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%a1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          %c1b = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%c1b[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%b1[] [] []) {id = 7 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%a1[] [] []) {id = 8 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
          memref.dealloc %c1b : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// A launch of two iterations: a looping core runs its herd's body once per
// iteration, so its chains are circular (unrolled) within one dispatch.

// CHECK-LABEL: aie.device(npu2)
// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.mem
// LOOP: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}})
// LOOP-NOT: repeat_count
// LOOP: } {{{.*}}air.loops, air.reruns

module {
  air.channel @in [1, 1]
  air.channel @to_core [1, 1]
  func.func @launch_reruns(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg0) in (%arg1=%c2) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 3 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%b1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%a1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Two passes filling one buffer, [a] x4 then [a] x4: every transfer is the
// one BD's, which sends the same in any order, so the chain is that BD,
// circular, whether the core runs once or loops.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.dma_start(S2MM, 0, ^[[BD:.*]], ^{{.*}})
// CHECK-NEXT: ^[[BD]]:
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[BD]]

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.dma_start(S2MM, 0, ^[[BD:.*]], ^{{.*}})
// LOOP-NEXT: ^[[BD]]:
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.dma_bd
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.next_bd ^[[BD]]

module {
  air.channel @in [1, 1]
  air.channel @to_core [1, 1]
  func.func @passes_one_buffer(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg0) in (%arg1=%c2) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 3 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// A channel concatenated from two (one stream after the other into a core's
// loops one after the other): the memtile's sibling put loops keep the core's
// order, a task each, not interleaved trip by trip.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd
// CHECK: aie.dma_start(MM2S, 0, ^{{.*}}, ^{{.*}}, repeat_count = 3)
// LOOP-LABEL: aie.device(npu2)

module {
  air.channel @to_core [1, 1]
  func.func @two_streams(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2a = memref.alloc() : memref<1024xi32, 1>
        %l2b = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2a[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2b[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @to_core[] (%b1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2a : memref<1024xi32, 1>
        memref.dealloc %l2b : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// Each of a core's two loops rotates a pair of buffers (ping-pong): two
// rotations taken one after the other, not one rotation over all four.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 1)
// LOOP-LABEL: aie.device(npu2)

module {
  air.channel @to_core [1, 1]
  func.func @two_rotations(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2a = memref.alloc() : memref<1024xi32, 1>
        %l2b = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2a[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2b[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          %c2_h = arith.constant 2 : index
          %a2 = memref.alloc() : memref<256xi32, 2>
          %b2 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c2_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%a2[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c2_h {
            air.channel.get @to_core[] (%b1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%b2[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a2 : memref<256xi32, 2>
          memref.dealloc %b2 : memref<256xi32, 2>
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2a : memref<1024xi32, 1>
        memref.dealloc %l2b : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// The core's two loops rotate the same pair, in the same order: taken one
// after the other they are still one rotation, a then b, which one circular
// chain over the pair repeats.

// CHECK-LABEL: aie.device(npu2)
// CHECK: %[[A:.*]] = aie.buffer(%{{.*}}) {sym_name = "buf1"}
// CHECK: %[[B:.*]] = aie.buffer(%{{.*}}) {sym_name = "buf0"}
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0, ^[[BD0:.*]], ^{{.*}})
// CHECK-NOT: repeat_count
// CHECK: ^[[BD0]]:
// CHECK: aie.dma_bd(%[[A]]
// CHECK: aie.dma_bd(%[[B]]
// CHECK: aie.dma_bd(%[[A]]
// CHECK: aie.dma_bd(%[[B]]
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.next_bd ^[[BD0]]

// A looping core's circular chain: the unit, one copy of the rotation.

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.mem(
// LOOP: aie.dma_start(S2MM, 0, ^[[BD0:.*]], ^{{.*}})
// LOOP-NEXT: ^[[BD0]]:
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.dma_bd(%buf1
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.next_bd ^[[BD1:.*]]
// LOOP-NEXT: ^[[BD1]]:
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.dma_bd(%buf0
// LOOP-NEXT: aie.use_lock
// LOOP-NEXT: aie.next_bd ^[[BD0]]

module {
  air.channel @to_core [1, 1]
  func.func @one_rotation_two_loops(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2a = memref.alloc() : memref<1024xi32, 1>
        %l2b = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2a[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2b[%i] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c2_h = arith.constant 2 : index
          %c4_h = arith.constant 4 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c2_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%b1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
          }
          scf.for %j = %c0_h to %c4_h step %c2_h {
            air.channel.get @to_core[] (%a1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
            air.channel.get @to_core[] (%b1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2a : memref<1024xi32, 1>
        memref.dealloc %l2b : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// A core taking two buffers in turn as a branch in one loop picks them
// (dflash's heads, the kernel toggling which one is next): the branch's arms
// are that loop's, not a pass over one buffer each, so the buffers rotate on
// one pair of locks of two credits.

// CHECK-LABEL: aie.device(npu2)
// CHECK-NOT: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 1
// CHECK: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 2
// CHECK-NOT: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 1
// CHECK: aie.core(%tile_0_2)

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 2

module {
  air.channel @to_core [1, 1]
  func.func @branch_ping_pong(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    air.launch (%arg0) in (%arg1=%c2) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c256 = arith.constant 256 : index
        %c1024 = arith.constant 1024 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %i = %c0 to %c1024 step %c256 {
          air.channel.put @to_core[] (%l2[%i] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %c0_i32 = arith.constant 0 : i32
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          %flag = memref.alloc() : memref<1xi32, 2>
          scf.for %j = %c0_h to %c4_h step %c1_h {
            %f = memref.load %flag[%c0_h] : memref<1xi32, 2>
            %even = arith.cmpi eq, %f, %c0_i32 : i32
            scf.if %even {
              air.channel.get @to_core[] (%a1[] [] []) {id = 2 : i32} : (memref<256xi32, 2>)
            } else {
              air.channel.get @to_core[] (%b1[] [] []) {id = 3 : i32} : (memref<256xi32, 2>)
            }
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
          memref.dealloc %flag : memref<1xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}

// -----

// A peeled sliding window (bottleneck's): each trip of an outer loop takes a,
// then an inner loop takes b and a in turn. The outer loop holds the inner
// one, so it moves both buffers: one rotation on one pair of locks of two
// credits. (A pair each would leave the core and the DMA waiting on each
// other's lock.)

// CHECK-LABEL: aie.device(npu2)
// CHECK-NOT: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 1
// CHECK: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 2
// CHECK-NOT: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 1
// CHECK: aie.core(%tile_0_2)

// LOOP-LABEL: aie.device(npu2)
// LOOP: aie.lock(%tile_0_2, {{[0-9]+}}) {init = 2

module {
  air.channel @rows [1, 1]
  func.func @peeled_window(%src: memref<1024xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%a=%src) : memref<1024xi32> {
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c256 = arith.constant 256 : index
        %l2 = memref.alloc() : memref<1024xi32, 1>
        scf.for %o = %c0 to %c2 step %c1_0 {
          air.channel.put @rows[] (%l2[%c0] [%c256] [%c1_0]) {id = 1 : i32} : (memref<1024xi32, 1>)
          scf.for %i = %c0 to %c3 step %c1_0 {
            air.channel.put @rows[] (%l2[%c256] [%c256] [%c1_0]) {id = 2 : i32} : (memref<1024xi32, 1>)
            air.channel.put @rows[] (%l2[%c0] [%c256] [%c1_0]) {id = 3 : i32} : (memref<1024xi32, 1>)
          }
        }
        air.herd @herd_0 tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %c3_h = arith.constant 3 : index
          %a1 = memref.alloc() : memref<256xi32, 2>
          %b1 = memref.alloc() : memref<256xi32, 2>
          scf.for %o = %c0_h to %c2_h step %c1_h {
            air.channel.get @rows[] (%a1[] [] []) {id = 4 : i32} : (memref<256xi32, 2>)
            scf.for %j = %c0_h to %c3_h step %c1_h {
              air.channel.get @rows[] (%b1[] [] []) {id = 5 : i32} : (memref<256xi32, 2>)
              air.channel.get @rows[] (%a1[] [] []) {id = 6 : i32} : (memref<256xi32, 2>)
            }
          }
          memref.dealloc %a1 : memref<256xi32, 2>
          memref.dealloc %b1 : memref<256xi32, 2>
        }
        memref.dealloc %l2 : memref<1024xi32, 1>
      }
    }
    return
  }
}
