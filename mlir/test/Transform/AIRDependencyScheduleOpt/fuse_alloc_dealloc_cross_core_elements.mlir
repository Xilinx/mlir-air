//===- fuse_alloc_dealloc_cross_core_elements.mlir -------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-alloc-dealloc --split-input-file | FileCheck %s

// An L1 buffer allocated outside a herd is one buffer shared by the herd's
// cores. Here each core writes and reads it, but tile x writes row x and, after
// the other tile's signal, sends row 1-x: it reads elements only the other core
// writes. Giving each core a private copy would send unwritten data, so the
// alloc must stay outside the herd.

// CHECK-LABEL: func.func @swap_rows_signalled
// CHECK: memref.alloc() : memref<2x4xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2x4xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2x4xi32, 2 : i32>

module {
  air.channel @In [2, 1]
  air.channel @Sig [2, 1]
  air.channel @Out [2, 1]
  func.func @swap_rows_signalled(%in: memref<8xi32>, %out: memref<8xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %i0 = air.channel.put async @In[%c0, %c0] (%in[%c0] [%c4] [%c1]) : (memref<8xi32>)
    %i1 = air.channel.put async @In[%c1, %c0] (%in[%c4] [%c4] [%c1]) : (memref<8xi32>)
    %o0 = air.channel.get async @Out[%c0, %c0] (%out[%c0] [%c4] [%c1]) : (memref<8xi32>)
    %o1 = air.channel.get async @Out[%c1, %c0] (%out[%c4] [%c4] [%c1]) : (memref<8xi32>)
    %0 = air.segment @s async {
      %c2 = arith.constant 2 : index
      %cc1 = arith.constant 1 : index
      %t, %a = air.execute -> (memref<2x4xi32, 2 : i32>) {
        %al = memref.alloc() : memref<2x4xi32, 2 : i32>
        air.execute_terminator %al : memref<2x4xi32, 2 : i32>
      }
      %h = air.herd @h async [%t] tile (%x, %y) in (%sx=%c2, %sy=%cc1) args(%buf=%a) : memref<2x4xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k4 = arith.constant 4 : index
        %ts, %s = air.execute -> (memref<1xi32, 2 : i32>) {
          %sa = memref.alloc() : memref<1xi32, 2 : i32>
          air.execute_terminator %sa : memref<1xi32, 2 : i32>
        }
        %o = arith.subi %k1, %x : index
        // write my row x
        %g = air.channel.get async @In[%x, %y] (%buf[%x, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
        // signal the other tile (one element of my row) once my row is written
        %sp = air.channel.put async [%g] @Sig[%o, %y] (%buf[%x, %k0] [%k1, %k1] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
        // wait for the other tile's signal, then send the other tile's row
        %sg = air.channel.get async [%ts] @Sig[%x, %y] (%s[] [] []) : (memref<1xi32, 2 : i32>)
        %p = air.channel.put async [%sg, %g] @Out[%x, %y] (%buf[%o, %k0] [%k1, %k4] [%k4, %k1]) : (memref<2x4xi32, 2 : i32>)
      }
      %d = air.execute [%h] {
        memref.dealloc %a : memref<2x4xi32, 2 : i32>
      }
    }
    return
  }
}

// -----

// The write is guarded by the loop's induction variable: on tile x only
// iteration x stores, so tile x writes element x and reads element 1-x, which
// only the other tile writes.

// CHECK-LABEL: func.func @guarded_by_loop_iv
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2xi32, 2 : i32>
module {
  air.channel @Out [2, 1]
  func.func @guarded_by_loop_iv() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%b=%buf) : memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %v = arith.constant 7 : i32
        scf.for %i = %k0 to %k2 step %k1 {
          %mine = arith.cmpi eq, %i, %x : index
          scf.if %mine {
            memref.store %v, %b[%i] : memref<2xi32, 2 : i32>
          }
        }
        %o = arith.subi %k1, %x : index
        air.channel.put @Out[%x, %y] (%b[%o] [%k1] [%k1]) : (memref<2xi32, 2 : i32>)
      }
      memref.dealloc %buf : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// Omitted leading offsets are zeros: the get writes element 0 only, not the
// whole buffer. Tile 0 writes only element 0 and reads element 1, which only
// tile 1 writes.

// CHECK-LABEL: func.func @pattern_without_offsets
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2xi32, 2 : i32>
module {
  air.channel @In [2, 1]
  air.channel @Out [2, 1]
  func.func @pattern_without_offsets() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%b=%buf) : memref<2xi32, 2 : i32> {
        %k1 = arith.constant 1 : index
        %v = arith.constant 7 : i32
        air.channel.get @In[%x, %y] (%b[] [%k1] [%k1]) : (memref<2xi32, 2 : i32>)
        memref.store %v, %b[%x] : memref<2xi32, 2 : i32>
        air.channel.put @Out[%x, %y] (%b[%k1] [%k1] [%k1]) : (memref<2xi32, 2 : i32>)
      }
      memref.dealloc %buf : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// Integer casts change the index: x truncated to i1 and zero-extended is
// x mod 2, so tile 2 reads element 0, which tile 0 writes.

// CHECK-LABEL: func.func @index_through_casts
// CHECK: memref.alloc() : memref<3xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<3xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<3xi32, 2 : i32>
module {
  air.channel @Out [3, 1]
  func.func @index_through_casts() {
    air.segment @s {
      %c3 = arith.constant 3 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<3xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c3, %sy=%c1) args(%b=%buf) : memref<3xi32, 2 : i32> {
        %k1 = arith.constant 1 : index
        %v = arith.constant 7 : i32
        memref.store %v, %b[%x] : memref<3xi32, 2 : i32>
        %bit = arith.index_cast %x : index to i1
        %wide = arith.extui %bit : i1 to i32
        %i = arith.index_cast %wide : i32 to index
        air.channel.put @Out[%x, %y] (%b[%i] [%k1] [%k1]) : (memref<3xi32, 2 : i32>)
      }
      memref.dealloc %buf : memref<3xi32, 2 : i32>
    }
    return
  }
}

// -----

// A transfer's lanes outside the memref are not written: the vector<2xi32>
// write at [x, 1] writes only [x, 1], not [x + 1, 0]. Tile 0 reads [1, 0],
// which only tile 1 writes.

// CHECK-LABEL: func.func @out_of_bounds_lanes
// CHECK: memref.alloc() : memref<2x2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2x2xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2x2xi32, 2 : i32>
module {
  air.channel @Out [2, 1]
  func.func @out_of_bounds_lanes() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<2x2xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%b=%buf) : memref<2x2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %v = arith.constant 7 : i32
        %vv = arith.constant dense<7> : vector<2xi32>
        memref.store %v, %b[%x, %k0] : memref<2x2xi32, 2 : i32>
        vector.transfer_write %vv, %b[%x, %k1] {in_bounds = [false]} : vector<2xi32>, memref<2x2xi32, 2 : i32>
        %o = arith.subi %k1, %x : index
        air.channel.put @Out[%x, %y] (%b[%o, %k0] [%k1, %k1] [%k2, %k1]) : (memref<2x2xi32, 2 : i32>)
      }
      memref.dealloc %buf : memref<2x2xi32, 2 : i32>
    }
    return
  }
}

// -----

// The same buffer passed as two herd arguments is accessed through both:
// tile 0 writes element 1 through %bb, and tile 1 reads it through %a. The
// cores are not disjoint, so the buffer stays shared.

// CHECK-LABEL: func.func @buffer_passed_twice
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2xi32, 2 : i32>
module {
  air.channel @Out [2, 1]
  func.func @buffer_passed_twice() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%a=%buf, %bb=%buf) : memref<2xi32, 2 : i32>, memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %v = arith.constant 7 : i32
        %t0 = arith.cmpi eq, %x, %k0 : index
        scf.if %t0 {
          memref.store %v, %a[%k0] : memref<2xi32, 2 : i32>
          memref.store %v, %bb[%k1] : memref<2xi32, 2 : i32>
        } else {
          air.channel.put @Out[%x, %y] (%a[%k1] [%k1] [%k1]) : (memref<2xi32, 2 : i32>)
        }
      }
      memref.dealloc %buf : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// Tile x writes element x, then reads at an index an inner loop carries from a
// start the outer loop sets: elements 0 and 1, so it reads the element only
// the other tile writes.

// CHECK-LABEL: func.func @read_at_carried_index
// CHECK: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<2xi32, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<2xi32, 2 : i32>
module {
  air.channel @Out [2, 1]
  func.func @read_at_carried_index() {
    air.segment @s {
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %buf = memref.alloc() : memref<2xi32, 2 : i32>
      air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%b=%buf) : memref<2xi32, 2 : i32> {
        %k0 = arith.constant 0 : index
        %k1 = arith.constant 1 : index
        %k2 = arith.constant 2 : index
        %v = arith.constant 7 : i32
        memref.store %v, %b[%x] : memref<2xi32, 2 : i32>
        scf.for %i = %k0 to %k2 step %k1 {
          %r = scf.for %j = %k0 to %k1 step %k1 iter_args(%p = %i) -> (index) {
            air.channel.put @Out[%x, %y] (%b[%p] [%k1] [%k1]) : (memref<2xi32, 2 : i32>)
            %n = arith.addi %p, %k1 : index
            scf.yield %n : index
          }
        }
      }
      memref.dealloc %buf : memref<2xi32, 2 : i32>
    }
    return
  }
}

// -----

// Each core fills the whole buffer and then reads it. It is still one buffer
// the cores share: each may read what another core's fill left there. So the
// alloc stays outside the herd.

// CHECK-LABEL: func.func @every_core_fills_then_reads
// CHECK: memref.alloc() : memref<64xbf16, 2 : i32>
// CHECK: air.herd @h
// CHECK-NOT: memref.alloc() : memref<64xbf16, 2 : i32>
// CHECK: memref.dealloc %{{.*}} : memref<64xbf16, 2 : i32>

module {
  func.func private @sink(memref<16xbf16, 2 : i32>)
  func.func @every_core_fills_then_reads() {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %scratch = memref.alloc() : memref<64xbf16, 2 : i32>
    air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) args(%buf=%scratch) : memref<64xbf16, 2 : i32> {
      %c0 = arith.constant 0 : index
      %cst = arith.constant 2.0 : bf16
      %cst0 = arith.constant 0.0 : bf16
      linalg.fill ins(%cst : bf16) outs(%buf : memref<64xbf16, 2 : i32>)
      %v = vector.transfer_read %buf[%c0], %cst0 {in_bounds = [true]} : memref<64xbf16, 2 : i32>, vector<16xbf16>
      %priv = memref.alloc() : memref<16xbf16, 2 : i32>
      vector.transfer_write %v, %priv[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16, 2 : i32>
      func.call @sink(%priv) : (memref<16xbf16, 2 : i32>) -> ()
      memref.dealloc %priv : memref<16xbf16, 2 : i32>
    }
    memref.dealloc %scratch : memref<64xbf16, 2 : i32>
    return
  }
}
