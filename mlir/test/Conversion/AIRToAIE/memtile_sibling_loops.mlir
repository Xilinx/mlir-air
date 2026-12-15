//===- memtile_sibling_loops.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" -split-input-file | FileCheck %s

// A memtile takes one stream in two loops, one after the other, each loop
// ping-ponging over a pair of buffers of its own: 6 blocks into %a0 / %a1,
// each sent to cores A and B, then 10 into %b0 / %b1, sent to B alone. The
// stream's blocks come in that order, so each loop is a task of its own with
// its own repeat count, on the S2MM channel and on B's MM2S channel. One
// chain cycling over all four buffers would give A half of its blocks.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S, 0, ^[[A0:.*]], ^{{.*}})
// CHECK-NEXT: ^[[A0]]:
// CHECK: aie.dma_bd(%a0
// CHECK: aie.dma_bd(%a1
// CHECK: aie.next_bd ^[[A0]]
// CHECK: aie.dma_start(MM2S, 1, ^{{.*}}, ^{{.*}}, repeat_count = 2)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%a0
// CHECK: aie.dma_bd(%a1
// CHECK: aie.dma_start(MM2S, 1, ^{{.*}}, ^{{.*}}, repeat_count = 4)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%b0
// CHECK: aie.dma_bd(%b1
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 2)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%a0
// CHECK: aie.dma_bd(%a1
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 4)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%b0
// CHECK: aie.dma_bd(%b1

module {
  air.channel @rd [1, 1]
  air.channel @to_a [1, 1]
  air.channel @to_b [1, 1]
  func.func @phases(%src: memref<4096xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%s=%src) : memref<4096xi32> {
      air.channel.put @rd[] (%s[] [] []) : (memref<4096xi32>)
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c6 = arith.constant 6 : index
        %c10 = arith.constant 10 : index
        %a0 = memref.alloc() {sym_name = "a0"} : memref<256xi32, 1>
        %a1 = memref.alloc() {sym_name = "a1"} : memref<256xi32, 1>
        %b0 = memref.alloc() {sym_name = "b0"} : memref<256xi32, 1>
        %b1 = memref.alloc() {sym_name = "b1"} : memref<256xi32, 1>
        scf.for %i = %c0 to %c6 step %c2 {
          air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_a[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_a[] (%a1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
        }
        scf.for %i = %c0 to %c10 step %c2 {
          air.channel.get @rd[] (%b0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%b0[] [] []) : (memref<256xi32, 1>)
          air.channel.get @rd[] (%b1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%b1[] [] []) : (memref<256xi32, 1>)
        }
        air.herd @core_a tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c6_h = arith.constant 6 : index
          %x = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c6_h step %c1_h {
            air.channel.get @to_a[] (%x[] [] []) : (memref<256xi32, 2>)
          }
          memref.dealloc %x : memref<256xi32, 2>
        }
        air.herd @core_b tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c16_h = arith.constant 16 : index
          %y = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c16_h step %c1_h {
            air.channel.get @to_b[] (%y[] [] []) : (memref<256xi32, 2>)
          }
          memref.dealloc %y : memref<256xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// The second loop fills the first loop's buffers again: one rotation spread
// over two loops, kept as one chain over %a0 / %a1.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0, ^[[S0:.*]], ^{{.*}})
// CHECK-NEXT: ^[[S0]]:
// CHECK: aie.dma_bd(%a0
// CHECK: aie.dma_bd(%a1
// CHECK: aie.next_bd ^[[S0]]

module {
  air.channel @rd [1, 1]
  air.channel @to_b [1, 1]
  func.func @shared_buffers(%src: memref<4096xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%s=%src) : memref<4096xi32> {
      air.channel.put @rd[] (%s[] [] []) : (memref<4096xi32>)
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c6 = arith.constant 6 : index
        %c10 = arith.constant 10 : index
        %a0 = memref.alloc() {sym_name = "a0"} : memref<256xi32, 1>
        %a1 = memref.alloc() {sym_name = "a1"} : memref<256xi32, 1>
        scf.for %i = %c0 to %c6 step %c2 {
          air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
        }
        scf.for %i = %c0 to %c10 step %c2 {
          air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
          air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
        }
        air.herd @core_b tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c16_h = arith.constant 16 : index
          %y = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c16_h step %c1_h {
            air.channel.get @to_b[] (%y[] [] []) : (memref<256xi32, 2>)
          }
          memref.dealloc %y : memref<256xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// The two loops inside a loop they share take turns every trip of it, an
// order that tasks run one after the other cannot keep: not split.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK-NOT: repeat_count
// CHECK: aie.end

module {
  air.channel @rd [1, 1]
  air.channel @to_b [1, 1]
  func.func @phases_in_a_loop(%src: memref<8192xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%s=%src) : memref<8192xi32> {
      air.channel.put @rd[] (%s[] [] []) : (memref<8192xi32>)
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c6 = arith.constant 6 : index
        %c10 = arith.constant 10 : index
        %a0 = memref.alloc() {sym_name = "a0"} : memref<256xi32, 1>
        %a1 = memref.alloc() {sym_name = "a1"} : memref<256xi32, 1>
        %b0 = memref.alloc() {sym_name = "b0"} : memref<256xi32, 1>
        %b1 = memref.alloc() {sym_name = "b1"} : memref<256xi32, 1>
        scf.for %r = %c0 to %c2 step %c1_0 {
          scf.for %i = %c0 to %c6 step %c2 {
            air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
            air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
          }
          scf.for %i = %c0 to %c10 step %c2 {
            air.channel.get @rd[] (%b0[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%b0[] [] []) : (memref<256xi32, 1>)
            air.channel.get @rd[] (%b1[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%b1[] [] []) : (memref<256xi32, 1>)
          }
        }
        air.herd @core_b tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c32_h = arith.constant 32 : index
          %y = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c32_h step %c1_h {
            air.channel.get @to_b[] (%y[] [] []) : (memref<256xi32, 2>)
          }
          memref.dealloc %y : memref<256xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// The same phases in a launch run again on every trip of a loop around it:
// not split either.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK-NOT: repeat_count
// CHECK: aie.end

module {
  air.channel @rd [1, 1]
  air.channel @to_b [1, 1]
  func.func @phases_in_a_launch_loop(%src: memref<4096xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    scf.for %w = %c0 to %c3 step %c1 {
      air.launch (%arg0) in (%arg1=%c1) args(%s=%src) : memref<4096xi32> {
        air.channel.put @rd[] (%s[] [] []) : (memref<4096xi32>)
        air.segment @seg0 {
          %c0_0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c2 = arith.constant 2 : index
          %c6 = arith.constant 6 : index
          %c10 = arith.constant 10 : index
          %a0 = memref.alloc() {sym_name = "a0"} : memref<256xi32, 1>
          %a1 = memref.alloc() {sym_name = "a1"} : memref<256xi32, 1>
          %b0 = memref.alloc() {sym_name = "b0"} : memref<256xi32, 1>
          %b1 = memref.alloc() {sym_name = "b1"} : memref<256xi32, 1>
          scf.for %i = %c0_0 to %c6 step %c2 {
            air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
            air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
          }
          scf.for %i = %c0_0 to %c10 step %c2 {
            air.channel.get @rd[] (%b0[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%b0[] [] []) : (memref<256xi32, 1>)
            air.channel.get @rd[] (%b1[] [] []) : (memref<256xi32, 1>)
            air.channel.put @to_b[] (%b1[] [] []) : (memref<256xi32, 1>)
          }
          air.herd @core_b tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
            %c0_h = arith.constant 0 : index
            %c1_h = arith.constant 1 : index
            %c16_h = arith.constant 16 : index
            %y = memref.alloc() : memref<256xi32, 2>
            scf.for %j = %c0_h to %c16_h step %c1_h {
              air.channel.get @to_b[] (%y[] [] []) : (memref<256xi32, 2>)
            }
            memref.dealloc %y : memref<256xi32, 2>
          }
        }
      }
    }
    return
  }
}

// -----

// The first phase's single trip is straight-line code (a two-trip loop
// unrolled by ping-pong): it is a phase all the same, a task of its own
// before the loop's.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}})
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%a0
// CHECK: aie.dma_bd(%a1
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 4)
// CHECK-NEXT: ^
// CHECK-NEXT: aie.use_lock
// CHECK-NEXT: aie.dma_bd(%b0
// CHECK: aie.dma_bd(%b1

module {
  air.channel @rd [1, 1]
  air.channel @to_b [1, 1]
  func.func @straight_line_phase(%src: memref<3072xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) args(%s=%src) : memref<3072xi32> {
      air.channel.put @rd[] (%s[] [] []) : (memref<3072xi32>)
      air.segment @seg0 {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c10 = arith.constant 10 : index
        %a0 = memref.alloc() {sym_name = "a0"} : memref<256xi32, 1>
        %a1 = memref.alloc() {sym_name = "a1"} : memref<256xi32, 1>
        %b0 = memref.alloc() {sym_name = "b0"} : memref<256xi32, 1>
        %b1 = memref.alloc() {sym_name = "b1"} : memref<256xi32, 1>
        air.channel.get @rd[] (%a0[] [] []) : (memref<256xi32, 1>)
        air.channel.put @to_b[] (%a0[] [] []) : (memref<256xi32, 1>)
        air.channel.get @rd[] (%a1[] [] []) : (memref<256xi32, 1>)
        air.channel.put @to_b[] (%a1[] [] []) : (memref<256xi32, 1>)
        scf.for %i = %c0 to %c10 step %c2 {
          air.channel.get @rd[] (%b0[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%b0[] [] []) : (memref<256xi32, 1>)
          air.channel.get @rd[] (%b1[] [] []) : (memref<256xi32, 1>)
          air.channel.put @to_b[] (%b1[] [] []) : (memref<256xi32, 1>)
        }
        air.herd @core_b tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c12_h = arith.constant 12 : index
          %y = memref.alloc() : memref<256xi32, 2>
          scf.for %j = %c0_h to %c12_h step %c1_h {
            air.channel.get @to_b[] (%y[] [] []) : (memref<256xi32, 2>)
          }
          memref.dealloc %y : memref<256xi32, 2>
        }
      }
    }
    return
  }
}
