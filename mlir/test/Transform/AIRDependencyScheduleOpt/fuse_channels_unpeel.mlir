//===- fuse_channels_unpeel.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels --split-input-file | FileCheck %s

// Merging a peeled iteration back into its loop erases the peeled transfer
// and extends the loop by one iteration. This is only valid when the peeled
// transfer is exactly what the loop would do in that iteration, and the
// buffer holds the same data at that point.

// The last iteration of an outer loop, peeled together with its inner loop.
// Expected: merged; the outer loop gets one more iteration, the inner one
// does not.
// CHECK-LABEL: func.func @peeled_last
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c3{{.*}} step %c1
// CHECK-NEXT: scf.for %{{.*}} = %c0{{.*}} to %c4{{.*}} step %c1
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK-NOT: air.channel.put
// CHECK: air.herd
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c2{{.*}} step %c1
// CHECK: air.channel.get{{.*}}@channel_a
// CHECK: air.channel.get{{.*}}@channel_a
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @peeled_last() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %l2 = memref.alloc() : memref<3x32xi32, 1>
      scf.for %i = %c0 to %c2 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %o = arith.muli %j, %c8 : index
          air.channel.put @channel_a[] (%l2[%i, %o] [%c1, %c8] [%c4, %c1]) : (memref<3x32xi32, 1>)
        }
      }
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_b[] (%l2[%c2, %o] [%c1, %c8] [%c4, %c1]) : (memref<3x32xi32, 1>)
      }
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<3x32xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c2_h = arith.constant 2 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %i = %c0_h to %c2_h step %c1_h {
          scf.for %j = %c0_h to %c4_h step %c1_h {
            air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
          }
        }
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<3x32xi32, 1>
    }
    return
  }
}

// -----

// A peeled last step that moves part of its tile and pads the rest (a K
// tail). It differs from the loop's transfer. Expected: not merged.
// CHECK-LABEL: func.func @padded_tail
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK: air.channel.put{{.*}}@channel_b{{.*}}pad_after
// CHECK: air.channel.get{{.*}}@channel_a
// CHECK: air.channel.get{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @padded_tail() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %l2 = memref.alloc() : memref<40xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<40xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c32] [%c4] [%c1]) {pad_before = array<i32: 0>, pad_after = array<i32: 4>} : (memref<40xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<40xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<40xi32, 1>
    }
    return
  }
}

// -----

// A peeled step at a different offset than the loop's next iteration (here
// the loop's first offset again). Expected: not merged.
// CHECK-LABEL: func.func @other_offset
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK: air.channel.put{{.*}}@channel_b
// CHECK: air.channel.get{{.*}}@channel_a
// CHECK: air.channel.get{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @other_offset() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %l2 = memref.alloc() : memref<40xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<40xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c0] [%c8] [%c1]) : (memref<40xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<40xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<40xi32, 1>
    }
    return
  }
}

// -----

// The peeled step matches the loop's next transfer, but the buffer is
// refilled in between, so the peeled step moves new data where the loop
// would move the old. Expected: not merged.
// CHECK-LABEL: func.func @refilled_between
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK: air.channel.get{{.*}}@channel_in
// CHECK: air.channel.put{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  air.channel @channel_in [1, 1]
  func.func @refilled_between() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %l2 = memref.alloc() : memref<40xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<40xi32, 1>)
      }
      air.channel.get @channel_in[] (%l2[] [] []) : (memref<40xi32, 1>)
      air.channel.put @channel_b[] (%l2[%c32] [%c8] [%c1]) : (memref<40xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<40xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<40xi32, 1>
    }
    return
  }
}

// -----

// A loop's first iteration peeled at every level, as in a peeled GEMM K
// loop: DDR to memtile to core. The memtile loop carries three channels (a
// fill and two puts), each preceded by its peeled transfer. Expected: merged,
// and the loop gets one more iteration in total, not one per channel. The
// core's peeled gets stay in place and are only renamed.
// CHECK-LABEL: func.func @peeled_first_all_sides
// CHECK: air.launch
// CHECK-NOT: @channel_in_p
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c4
// CHECK: air.channel.put{{.*}}@channel_in
// CHECK: air.segment
// CHECK-NOT: @channel_p0
// CHECK-NOT: @channel_p1
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c4
// CHECK: air.channel.get{{.*}}@channel_in
// CHECK: air.channel.put{{.*}}@channel_0
// CHECK: air.channel.put{{.*}}@channel_1
// CHECK: air.herd
// CHECK: air.channel.get{{.*}}@channel_0
// CHECK: air.channel.get{{.*}}@channel_1
// CHECK: scf.for %{{.*}} = %c1{{.*}} to %c4
// CHECK: air.channel.get{{.*}}@channel_0
// CHECK: air.channel.get{{.*}}@channel_1
module {
  air.channel @channel_in_p [1, 1]
  air.channel @channel_in [1, 1]
  air.channel @channel_p0 [1, 1]
  air.channel @channel_p1 [1, 1]
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  func.func @peeled_first_all_sides(%arg0: memref<64xi32>) {
    %c1_0 = arith.constant 1 : index
    air.launch (%lx) in (%ls=%c1_0) args(%src=%arg0) : memref<64xi32> {
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      air.channel.put @channel_in_p[] (%src[] [%c16] [%c1]) : (memref<64xi32>)
      scf.for %k = %c1 to %c4 step %c1 {
        %o = arith.muli %k, %c16 : index
        air.channel.put @channel_in[] (%src[%o] [%c16] [%c1]) : (memref<64xi32>)
      }
      air.segment @seg {
        %c0_s = arith.constant 0 : index
        %c1_s = arith.constant 1 : index
        %c4_s = arith.constant 4 : index
        %c8_s = arith.constant 8 : index
        %l2 = memref.alloc() : memref<16xi32, 1>
        air.channel.get @channel_in_p[] (%l2[] [] []) : (memref<16xi32, 1>)
        air.channel.put @channel_p0[] (%l2[%c0_s] [%c8_s] [%c1_s]) : (memref<16xi32, 1>)
        air.channel.put @channel_p1[] (%l2[%c8_s] [%c8_s] [%c1_s]) : (memref<16xi32, 1>)
        scf.for %k = %c1_s to %c4_s step %c1_s {
          air.channel.get @channel_in[] (%l2[] [] []) : (memref<16xi32, 1>)
          air.channel.put @channel_0[] (%l2[%c0_s] [%c8_s] [%c1_s]) : (memref<16xi32, 1>)
          air.channel.put @channel_1[] (%l2[%c8_s] [%c8_s] [%c1_s]) : (memref<16xi32, 1>)
        }
        air.herd @herd_0 tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%h=%l2) : memref<16xi32, 1> {
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %a = memref.alloc() : memref<8xi32, 2>
          %b = memref.alloc() : memref<8xi32, 2>
          air.channel.get @channel_p0[] (%a[] [] []) : (memref<8xi32, 2>)
          air.channel.get @channel_p1[] (%b[] [] []) : (memref<8xi32, 2>)
          scf.for %k = %c1_h to %c4_h step %c1_h {
            air.channel.get @channel_0[] (%a[] [] []) : (memref<8xi32, 2>)
            air.channel.get @channel_1[] (%b[] [] []) : (memref<8xi32, 2>)
          }
          memref.dealloc %a : memref<8xi32, 2>
          memref.dealloc %b : memref<8xi32, 2>
        }
        memref.dealloc %l2 : memref<16xi32, 1>
      }
    }
    return
  }
}

// -----

// A loop whose upper bound is not a multiple of its step: 0 to 10 by 4 runs
// at 0, 4 and 8, so its next iteration is at 12, not 10. Expected: the
// transfer at 10 is not merged.
// CHECK-LABEL: func.func @ub_off_step
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK: air.channel.put{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @ub_off_step() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c10 = arith.constant 10 : index
      %l2 = memref.alloc() : memref<16xi32, 1>
      scf.for %j = %c0 to %c10 step %c4 {
        air.channel.put @channel_a[] (%l2[%j] [%c4] [%c1]) : (memref<16xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c10] [%c4] [%c1]) : (memref<16xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<16xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c3_h = arith.constant 3 : index
        %l1 = memref.alloc() : memref<4xi32, 2>
        scf.for %j = %c0_h to %c3_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<4xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<4xi32, 2>)
        memref.dealloc %l1 : memref<4xi32, 2>
      }
      memref.dealloc %l2 : memref<16xi32, 1>
    }
    return
  }
}

// -----

// The same loop with the transfer at 12, its next iteration. Expected:
// merged, the loop running to 14.
// CHECK-LABEL: func.func @ub_next_step
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c14{{.*}} step %c4
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK-NOT: air.channel.put
// CHECK: air.herd
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @ub_next_step() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c10 = arith.constant 10 : index
      %c12 = arith.constant 12 : index
      %l2 = memref.alloc() : memref<16xi32, 1>
      scf.for %j = %c0 to %c10 step %c4 {
        air.channel.put @channel_a[] (%l2[%j] [%c4] [%c1]) : (memref<16xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c12] [%c4] [%c1]) : (memref<16xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<16xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c3_h = arith.constant 3 : index
        %l1 = memref.alloc() : memref<4xi32, 2>
        scf.for %j = %c0_h to %c3_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<4xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<4xi32, 2>)
        memref.dealloc %l1 : memref<4xi32, 2>
      }
      memref.dealloc %l2 : memref<16xi32, 1>
    }
    return
  }
}

// -----

// Two transfers after the loop, both at the loop's next offset, 32. Merged,
// the second would run at 40. Expected: only the first is merged.
// CHECK-LABEL: func.func @two_at_next
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c5{{.*}} step %c1
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK: air.channel.put{{.*}}@channel_c
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  air.channel @channel_c [1, 1]
  func.func @two_at_next() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %l2 = memref.alloc() : memref<48xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<48xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c32] [%c8] [%c1]) : (memref<48xi32, 1>)
      air.channel.put @channel_c[] (%l2[%c32] [%c8] [%c1]) : (memref<48xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<48xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        air.channel.get @channel_c[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<48xi32, 1>
    }
    return
  }
}

// -----

// Two transfers after the loop at 32 and 40, its next two offsets. Expected:
// both merged, the loop running to 6.
// CHECK-LABEL: func.func @two_next
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c6{{.*}} step %c1
// CHECK: air.channel.put{{.*}}@channel_a
// CHECK-NOT: air.channel.put
// CHECK: air.herd
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  air.channel @channel_c [1, 1]
  func.func @two_next() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %c40 = arith.constant 40 : index
      %l2 = memref.alloc() : memref<48xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<48xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c32] [%c8] [%c1]) : (memref<48xi32, 1>)
      air.channel.put @channel_c[] (%l2[%c40] [%c8] [%c1]) : (memref<48xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%h=%l2) : memref<48xi32, 1> {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        air.channel.get @channel_c[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<48xi32, 1>
    }
    return
  }
}

// -----

// A memtile buffer filled by a loop of gets, read, then filled by the loop's
// next get. Merged, that get would run before the read. Expected: not merged.
// CHECK-LABEL: func.func @get_then_read
// CHECK: air.channel.get{{.*}}@channel_a
// CHECK: memref.load
// CHECK: air.channel.get{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  func.func @get_then_read() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %l2 = memref.alloc() : memref<40xi32, 1>
      %out = memref.alloc() : memref<1xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.get @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<40xi32, 1>)
      }
      %v = memref.load %l2[%c0] : memref<40xi32, 1>
      memref.store %v, %out[%c0] : memref<1xi32, 1>
      air.channel.get @channel_b[] (%l2[%c32] [%c8] [%c1]) : (memref<40xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.put @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.put @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<40xi32, 1>
      memref.dealloc %out : memref<1xi32, 1>
    }
    return
  }
}

// -----

// The loop also carries channel_d, with nothing peeled. Extended for
// channel_b's merge, the loop would send channel_d once more too; left as it
// is, channel_b's transfer would be lost. Expected: not merged.
// CHECK-LABEL: func.func @loop_shared
// CHECK: scf.for %{{.*}} = %c0{{.*}} to %c4{{.*}} step %c1
// CHECK: air.channel.put{{.*}}@channel_b
module {
  air.channel @channel_a [1, 1]
  air.channel @channel_b [1, 1]
  air.channel @channel_d [1, 1]
  func.func @loop_shared() {
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %c32 = arith.constant 32 : index
      %l2 = memref.alloc() : memref<40xi32, 1>
      %l2d = memref.alloc() : memref<8xi32, 1>
      scf.for %j = %c0 to %c4 step %c1 {
        %o = arith.muli %j, %c8 : index
        air.channel.put @channel_a[] (%l2[%o] [%c8] [%c1]) : (memref<40xi32, 1>)
        air.channel.put @channel_d[] (%l2d[] [] []) : (memref<8xi32, 1>)
      }
      air.channel.put @channel_b[] (%l2[%c32] [%c8] [%c1]) : (memref<40xi32, 1>)
      air.herd @herd_0 tile (%x, %y) in (%sx=%c1, %sy=%c1) {
        %c0_h = arith.constant 0 : index
        %c1_h = arith.constant 1 : index
        %c4_h = arith.constant 4 : index
        %l1 = memref.alloc() : memref<8xi32, 2>
        %l1d = memref.alloc() : memref<8xi32, 2>
        scf.for %j = %c0_h to %c4_h step %c1_h {
          air.channel.get @channel_a[] (%l1[] [] []) : (memref<8xi32, 2>)
          air.channel.get @channel_d[] (%l1d[] [] []) : (memref<8xi32, 2>)
        }
        air.channel.get @channel_b[] (%l1[] [] []) : (memref<8xi32, 2>)
        memref.dealloc %l1 : memref<8xi32, 2>
        memref.dealloc %l1d : memref<8xi32, 2>
      }
      memref.dealloc %l2 : memref<40xi32, 1>
      memref.dealloc %l2d : memref<8xi32, 1>
    }
    return
  }
}
