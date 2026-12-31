//===- shared_l1_view_operands.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-dependency -air-to-aie='device=npu2 row-offset=2' | FileCheck %s

// A herd that takes a view of an L1 buffer uses the buffer: the view is
// rebuilt in its cores on the buffer, and the buffer is placed once.

// One herd writes the buffer, the other reads its second half through a view.
// CHECK-LABEL: aie.device
// CHECK: %[[BUF:.*]] = aie.buffer(%{{.*}}) {sym_name = "shared_l1{{[0-9]*}}"} : memref<32xi32, 2 : i32>
// CHECK-NOT: sym_name = "shared_l1
// CHECK: aie.core
// CHECK: memref.subview %[[BUF]][16] [16] [1]
// CHECK: aie.core
// CHECK: memref.store %{{.*}}, %[[BUF]]
// CHECK-LABEL: func.func @buffer_and_view
module {
  air.channel @out []
  func.func @buffer_and_view(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[16] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: 16>, 2 : i32>
        %full = air.token.alloc %buf : memref<32xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<32xi32, 2 : i32>
        air.herd @w tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf, %e=%empty, %f=%full) : memref<32xi32, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k32 = arith.constant 32 : index
          air.token.acquire %e
          scf.for %i = %k0 to %k32 step %k1 {
            %x = arith.index_cast %i : index to i32
            memref.store %x, %b[%i] : memref<32xi32, 2 : i32>
          }
          air.token.release %f
        }
        air.herd @r tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%h=%v, %e=%empty, %f=%full) : memref<16xi32, strided<[1], offset: 16>, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=3} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k16 = arith.constant 16 : index
          %loc = memref.alloc() : memref<16xi32, 2 : i32>
          air.token.acquire %f
          scf.for %i = %k0 to %k16 step %k1 {
            %x = memref.load %h[%i] : memref<16xi32, strided<[1], offset: 16>, 2 : i32>
            memref.store %x, %loc[%i] : memref<16xi32, 2 : i32>
          }
          air.token.release %e
          air.channel.put @out[] (%loc[] [] []) : (memref<16xi32, 2 : i32>)
          memref.dealloc %loc : memref<16xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
      air.channel.get @out[] (%o[] [] []) : (memref<16xi32>)
    }
    return
  }
}

// -----

// Two herds take the two halves of one buffer as views: one buffer, a view of
// it in each core.
// CHECK-LABEL: aie.device
// CHECK: %[[BUF:.*]] = aie.buffer(%{{.*}}) {sym_name = "shared_l1{{[0-9]*}}"} : memref<32xi32, 2 : i32>
// CHECK-NOT: sym_name = "shared_l1
// CHECK: aie.core
// CHECK: memref.subview %[[BUF]][16] [16] [1]
// CHECK: aie.core
// CHECK: memref.subview %[[BUF]][0] [16] [1]
// CHECK-LABEL: func.func @two_views
module {
  air.channel @out []
  func.func @two_views(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %lo = memref.subview %buf[0] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1]>, 2 : i32>
        %hi = memref.subview %buf[16] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: 16>, 2 : i32>
        %full = air.token.alloc %buf : memref<32xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<32xi32, 2 : i32>
        air.herd @w tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%lo, %e=%empty, %f=%full) : memref<16xi32, strided<[1]>, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k16 = arith.constant 16 : index
          air.token.acquire %e
          scf.for %i = %k0 to %k16 step %k1 {
            %x = arith.index_cast %i : index to i32
            memref.store %x, %b[%i] : memref<16xi32, strided<[1]>, 2 : i32>
          }
          air.token.release %f
        }
        air.herd @r tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%h=%hi, %e=%empty, %f=%full) : memref<16xi32, strided<[1], offset: 16>, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=3} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k16 = arith.constant 16 : index
          %loc = memref.alloc() : memref<16xi32, 2 : i32>
          air.token.acquire %f
          scf.for %i = %k0 to %k16 step %k1 {
            %x = memref.load %h[%i] : memref<16xi32, strided<[1], offset: 16>, 2 : i32>
            memref.store %x, %loc[%i] : memref<16xi32, 2 : i32>
          }
          air.token.release %e
          air.channel.put @out[] (%loc[] [] []) : (memref<16xi32, 2 : i32>)
          memref.dealloc %loc : memref<16xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
      air.channel.get @out[] (%o[] [] []) : (memref<16xi32>)
    }
    return
  }
}

// -----

// One herd takes a view of a buffer no other herd takes: the buffer is the
// core's own, with the view rebuilt on it.
// CHECK-LABEL: aie.device
// CHECK: %[[OWN:.*]] = aie.buffer(%{{.*}}) {{.*}}: memref<32xi32, 2 : i32>
// CHECK: aie.core
// CHECK: memref.subview %[[OWN]][16] [16] [1]
// CHECK-LABEL: func.func @own_view
module {
  air.channel @out []
  func.func @own_view(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[16] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: 16>, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%v) : memref<16xi32, strided<[1], offset: 16>, 2 : i32> attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k16 = arith.constant 16 : index
          %loc = memref.alloc() : memref<16xi32, 2 : i32>
          scf.for %i = %k0 to %k16 step %k1 {
            %x = arith.index_cast %i : index to i32
            memref.store %x, %b[%i] : memref<16xi32, strided<[1], offset: 16>, 2 : i32>
            %y = memref.load %b[%i] : memref<16xi32, strided<[1], offset: 16>, 2 : i32>
            memref.store %y, %loc[%i] : memref<16xi32, 2 : i32>
          }
          air.channel.put @out[] (%loc[] [] []) : (memref<16xi32, 2 : i32>)
          memref.dealloc %loc : memref<16xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
      air.channel.get @out[] (%o[] [] []) : (memref<16xi32>)
    }
    return
  }
}

// -----

// Without counting tokens, a buffer one herd takes whole and another through a
// view is shared by two cores: an error, as for the buffer itself.
module {
  func.func @untokened_view() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[16] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: 16>, 2 : i32>
        // expected-note @below {{accessed by the core at (0, 2)}}
        air.herd @w tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<32xi32, 2 : i32> attributes {x_loc=0, y_loc=2} {
          %k16 = arith.constant 16 : index
          %x = arith.constant 7 : i32
          memref.store %x, %b[%k16] : memref<32xi32, 2 : i32>
        }
        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @r tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%h=%v) : memref<16xi32, strided<[1], offset: 16>, 2 : i32> attributes {x_loc=0, y_loc=3} {
          %k0 = arith.constant 0 : index
          %loc = memref.alloc() : memref<16xi32, 2 : i32>
          %x = memref.load %h[%k0] : memref<16xi32, strided<[1], offset: 16>, 2 : i32>
          memref.store %x, %loc[%k0] : memref<16xi32, 2 : i32>
          memref.dealloc %loc : memref<16xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// A view whose offset the core cannot compute (a value of the segment).
module {
  func.func @runtime_offset(%n: index) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%m=%n) : index {
      air.segment @s args(%off=%m) : index {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        // expected-error @below {{views an L1 buffer a herd takes with an offset, size or stride the core cannot compute}}
        %v = memref.subview %buf[%off] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: ?>, 2 : i32>
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%v) : memref<16xi32, strided<[1], offset: ?>, 2 : i32> attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %x = arith.constant 7 : i32
          memref.store %x, %b[%k0] : memref<16xi32, strided<[1], offset: ?>, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// A view of a view of the buffer, the first with an offset that is a constant
// of the segment: the core rebuilds both, with a copy of the constant.
// CHECK-LABEL: aie.device
// CHECK: %[[BUF:.*]] = aie.buffer(%{{.*}}) {sym_name = "shared_l1{{[0-9]*}}"} : memref<32xi32, 2 : i32>
// CHECK-NOT: sym_name = "shared_l1
// CHECK: aie.core
// CHECK: %[[C8:.*]] = arith.constant 8 : index
// CHECK: %[[W:.*]] = memref.subview %[[BUF]][%[[C8]]] [24] [1]
// CHECK: memref.subview %[[W]][8] [16] [1]
// CHECK-LABEL: func.func @view_of_a_view
module {
  air.channel @out []
  func.func @view_of_a_view(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0) : memref<16xi32> {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %c8 = arith.constant 8 : index
        %w = memref.subview %buf[%c8] [24] [1] : memref<32xi32, 2 : i32> to memref<24xi32, strided<[1], offset: ?>, 2 : i32>
        %v = memref.subview %w[8] [16] [1] : memref<24xi32, strided<[1], offset: ?>, 2 : i32> to memref<16xi32, strided<[1], offset: ?>, 2 : i32>
        %full = air.token.alloc %buf : memref<32xi32, 2 : i32>
        %empty = air.token.alloc %buf init(1) : memref<32xi32, 2 : i32>
        air.herd @w tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf, %e=%empty, %f=%full) : memref<32xi32, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k32 = arith.constant 32 : index
          air.token.acquire %e
          scf.for %i = %k0 to %k32 step %k1 {
            %x = arith.index_cast %i : index to i32
            memref.store %x, %b[%i] : memref<32xi32, 2 : i32>
          }
          air.token.release %f
        }
        air.herd @r tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%h=%v, %e=%empty, %f=%full) : memref<16xi32, strided<[1], offset: ?>, 2 : i32>, !air.token, !air.token attributes {x_loc=0, y_loc=3} {
          %k0 = arith.constant 0 : index
          %k1 = arith.constant 1 : index
          %k16 = arith.constant 16 : index
          %loc = memref.alloc() : memref<16xi32, 2 : i32>
          air.token.acquire %f
          scf.for %i = %k0 to %k16 step %k1 {
            %x = memref.load %h[%i] : memref<16xi32, strided<[1], offset: ?>, 2 : i32>
            memref.store %x, %loc[%i] : memref<16xi32, 2 : i32>
          }
          air.token.release %e
          air.channel.put @out[] (%loc[] [] []) : (memref<16xi32, 2 : i32>)
          memref.dealloc %loc : memref<16xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
      air.channel.get @out[] (%o[] [] []) : (memref<16xi32>)
    }
    return
  }
}


// -----

// The two cores of one herd take only a view of the buffer and exchange data
// through it (each reads the element the other writes), with no counting
// tokens: shared by two cores, an error, not a copy per core.
module {
  func.func @exchange_through_view() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        // expected-error @below {{L1 buffer is shared by 2 cores with no counting tokens}}
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[16] [2] [1] : memref<32xi32, 2 : i32> to memref<2xi32, strided<[1], offset: 16>, 2 : i32>
        // expected-note @below {{accessed by the core at (0, 2)}}
        // expected-note @below {{accessed by the core at (0, 3)}}
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) args(%b=%v) : memref<2xi32, strided<[1], offset: 16>, 2 : i32> attributes {x_loc=0, y_loc=2} {
          %k1 = arith.constant 1 : index
          %x = arith.index_cast %ty : index to i32
          memref.store %x, %b[%ty] : memref<2xi32, strided<[1], offset: 16>, 2 : i32>
          %o = arith.subi %k1, %ty : index
          %y = memref.load %b[%o] : memref<2xi32, strided<[1], offset: 16>, 2 : i32>
          %loc = memref.alloc() : memref<1xi32, 2 : i32>
          memref.store %y, %loc[%ty] : memref<1xi32, 2 : i32>
          memref.dealloc %loc : memref<1xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// The view's offset is a scalar the herd also takes: the core rebuilds the
// view with the value it reads for that operand.
// CHECK-LABEL: aie.device
// CHECK: aie.core
// CHECK: %[[OFF:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: memref.subview %{{.*}}[%[[OFF]]] [16] [1]
// CHECK-LABEL: func.func @offset_operand
module {
  air.channel @out []
  func.func @offset_operand(%arg0: memref<16xi32>, %n: index) {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) args(%o=%arg0, %m=%n) : memref<16xi32>, index {
      air.segment @s args(%off=%m) : index {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[%off] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: ?>, 2 : i32>
        // expected-warning @below {{Herd RTP buffer allocated but herd lock disabled}}
        // expected-warning @below {{Enabling herd lock for RTP buffer synchronization}}
        air.herd @h tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%v, %k=%off) : memref<16xi32, strided<[1], offset: ?>, 2 : i32>, index attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %x = arith.constant 7 : i32
          memref.store %x, %b[%k0] : memref<16xi32, strided<[1], offset: ?>, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// A herd far from the buffer's writer takes a view of it but never uses it:
// it does not take part, and the buffer is placed with its writer alone.
// CHECK-LABEL: aie.device
// CHECK: aie.buffer(%{{.*}}) {{.*}}: memref<32xi32, 2 : i32>
// CHECK-LABEL: func.func @unused_view_far_away
module {
  func.func @unused_view_far_away() {
    %c1 = arith.constant 1 : index
    air.launch (%a) in (%sa=%c1) {
      air.segment @s {
        %c1_0 = arith.constant 1 : index
        %buf = memref.alloc() : memref<32xi32, 2 : i32>
        %v = memref.subview %buf[16] [16] [1] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[1], offset: 16>, 2 : i32>
        air.herd @w tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%b=%buf) : memref<32xi32, 2 : i32> attributes {x_loc=0, y_loc=2} {
          %k0 = arith.constant 0 : index
          %x = arith.constant 7 : i32
          memref.store %x, %b[%k0] : memref<32xi32, 2 : i32>
        }
        air.herd @far tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%h=%v) : memref<16xi32, strided<[1], offset: 16>, 2 : i32> attributes {x_loc=3, y_loc=5} {
          %k0 = arith.constant 0 : index
          %loc = memref.alloc() : memref<1xi32, 2 : i32>
          %x = arith.constant 1 : i32
          memref.store %x, %loc[%k0] : memref<1xi32, 2 : i32>
          memref.dealloc %loc : memref<1xi32, 2 : i32>
        }
        memref.dealloc %buf : memref<32xi32, 2 : i32>
      }
    }
    return
  }
}
