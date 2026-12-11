//===- shrink_memref_sizes_by_access_loop_offsets.mlir --------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-shrink-memref-sizes-by-access -split-input-file | FileCheck %s

// Channel transfers whose offset a loop walks. While every access to the
// buffer is one trip wide, the buffer is sized for one trip. An access wider
// than that reads what several trips wrote, and then every trip's slice has to
// fit the shrunk buffer.

// Five 64-element slices fill 320 elements and only the first 256 are sent
// on. Shrunk to 256, the last slice would be past the end.

// CHECK-LABEL: func.func @loop_reaches_past
// CHECK: memref.alloc() : memref<384xbf16, 1>
// CHECK-NOT: memref<256xbf16, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @loop_reaches_past() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c5 = arith.constant 5 : index
        %t, %buf = air.execute -> (memref<384xbf16, 1>) {
          %a = memref.alloc() : memref<384xbf16, 1>
          air.execute_terminator %a : memref<384xbf16, 1>
        }
        %g = scf.for %r = %c0 to %c5 step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 64)>(%r)
          %gi = air.channel.get async [%tok] @in[] (%buf[%off] [64] [1]) : (memref<384xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = air.channel.put async [%g] @out[] (%buf[0] [256] [1]) : (memref<384xbf16, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<384xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// Four slices, 256 elements, all sent on: every trip fits, and the buffer
// shrinks to them.

// CHECK-LABEL: func.func @loop_within
// CHECK: memref.alloc() {air.shrinkage = true} : memref<256xbf16, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @loop_within() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4 = arith.constant 4 : index
        %t, %buf = air.execute -> (memref<384xbf16, 1>) {
          %a = memref.alloc() : memref<384xbf16, 1>
          air.execute_terminator %a : memref<384xbf16, 1>
        }
        %g = scf.for %r = %c0 to %c4 step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 64)>(%r)
          %gi = air.channel.get async [%tok] @in[] (%buf[%off] [64] [1]) : (memref<384xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = air.channel.put async [%g] @out[] (%buf[0] [256] [1]) : (memref<384xbf16, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<384xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// A core fills its buffer with a loop of gets, then reads the first 256
// elements with a vector transfer. The gets reach 320.

// CHECK-LABEL: func.func @herd_loop_then_vector_read
// CHECK: memref.alloc() : memref<384xbf16, 2>
// CHECK-NOT: memref<256xbf16, 2>

module {
  air.channel @in [1, 1]
  func.func @herd_loop_then_vector_read() {
    %c1 = arith.constant 1 : index
    air.launch (%arg0) in (%arg1=%c1) {
      air.segment @seg {
        %t0, %alloc = air.execute -> (memref<384xbf16, 2>) {
          %a = memref.alloc() : memref<384xbf16, 2>
          air.execute_terminator %a : memref<384xbf16, 2>
        }
        %c1_one = arith.constant 1 : index
        %t1 = air.herd @herd_0 async [%t0] tile (%tx, %ty) in (%sx=%c1_one, %sy=%c1_one) args(%buf=%alloc) : memref<384xbf16, 2> {
          %c0 = arith.constant 0 : index
          %c1_0 = arith.constant 1 : index
          %c5 = arith.constant 5 : index
          %pad = arith.constant 0.000000e+00 : bf16
          scf.for %r = %c0 to %c5 step %c1_0 {
            %off = affine.apply affine_map<(d0) -> (d0 * 64)>(%r)
            air.channel.get @in[] (%buf[%off] [64] [1]) : (memref<384xbf16, 2>)
          }
          %v = vector.transfer_read %buf[%c0], %pad {in_bounds = [true]} : memref<384xbf16, 2>, vector<256xbf16>
          vector.transfer_write %v, %buf[%c0] {in_bounds = [true]} : vector<256xbf16>, memref<384xbf16, 2>
        }
        %t2 = air.execute [%t1] {
          memref.dealloc %alloc : memref<384xbf16, 2>
        }
      }
    }
    return
  }
}

// -----

// The trip count is only known at run time, so the slices' reach is not
// known; another access is wider than one slice, and the buffer is not
// shrunk.

// CHECK-LABEL: func.func @loop_unknown_trips
// CHECK: memref.alloc() : memref<384xbf16, 1>
// CHECK-NOT: air.shrinkage

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @loop_unknown_trips(%n: index) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) args(%nl=%n) : index {
      %1 = air.segment @seg async args(%ns=%nl) : index {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t, %buf = air.execute -> (memref<384xbf16, 1>) {
          %a = memref.alloc() : memref<384xbf16, 1>
          air.execute_terminator %a : memref<384xbf16, 1>
        }
        %g = scf.for %r = %c0 to %ns step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 64)>(%r)
          %gi = air.channel.get async [%tok] @in[] (%buf[%off] [64] [1]) : (memref<384xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = air.channel.put async [%g] @out[] (%buf[0] [256] [1]) : (memref<384xbf16, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<384xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// Each trip's get writes 64 whole rows; two parallel instances each send one
// half of those rows' columns. The halves are per instance, not per trip, and
// the buffer holds one trip's rows.

// CHECK-LABEL: func.func @parallel_halves
// CHECK: memref.alloc() {air.shrinkage = true} : memref<64x256xbf16, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [2, 1]
  func.func @parallel_halves() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c64 = arith.constant 64 : index
        %c512 = arith.constant 512 : index
        %t, %buf = air.execute -> (memref<512x256xbf16, 1>) {
          %a = memref.alloc() : memref<512x256xbf16, 1>
          air.execute_terminator %a : memref<512x256xbf16, 1>
        }
        %g = scf.for %r = %c0 to %c512 step %c64 iter_args(%tok = %t) -> (!air.async.token) {
          %gi = air.channel.get async [%tok] @in[] (%buf[%r, %c0] [64, 256] [256, 1]) : (memref<512x256xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = scf.parallel (%h) = (%c0) to (%c2) step (%c1_0) init (%g) -> !air.async.token {
          %col = affine.apply affine_map<(d0) -> (d0 * 128)>(%h)
          %pi = air.channel.put async [%g] @out[%h, %c0] (%buf[%c0, %col] [64, 128] [256, 1]) : (memref<512x256xbf16, 1>)
          scf.reduce(%pi : !air.async.token) {
          ^bb0(%a0: !air.async.token, %a1: !air.async.token):
            %w = air.wait_all async [%a0, %a1]
            scf.reduce.return %w : !air.async.token
          }
        }
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<512x256xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// A loop of gets and a loop of puts walk the same 64-column tiles of a K
// panel, one tile per trip each: every access is one trip wide, so the buffer
// holds one tile.

// CHECK-LABEL: func.func @tile_per_trip
// CHECK: memref.alloc() {air.shrinkage = true} : memref<64x64xbf16, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @tile_per_trip() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c64 = arith.constant 64 : index
        %c256 = arith.constant 256 : index
        %t, %buf = air.execute -> (memref<64x256xbf16, 1>) {
          %a = memref.alloc() : memref<64x256xbf16, 1>
          air.execute_terminator %a : memref<64x256xbf16, 1>
        }
        %g = scf.for %k = %c0 to %c256 step %c64 iter_args(%tok = %t) -> (!air.async.token) {
          %gi = air.channel.get async [%tok] @in[] (%buf[%c0, %k] [64, 64] [256, 1]) : (memref<64x256xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = scf.for %k = %c0 to %c256 step %c64 iter_args(%tok = %t) -> (!air.async.token) {
          %pi = air.channel.put async [%tok] @out[] (%buf[%c0, %k] [64, 64] [256, 1]) : (memref<64x256xbf16, 1>)
          scf.yield %pi : !air.async.token
        }
        %4 = air.execute [%g, %p] {
          memref.dealloc %buf : memref<64x256xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// Two-row slices of a flat buffer: the walked offset is in rows of 32, which
// no memref dim has. The slices reach 320 and the put sends 256, so the buffer
// is not shrunk.

// CHECK-LABEL: func.func @wrapped_rows
// CHECK: memref.alloc() : memref<384xbf16, 1>
// CHECK-NOT: air.shrinkage

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @wrapped_rows() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c5 = arith.constant 5 : index
        %t, %buf = air.execute -> (memref<384xbf16, 1>) {
          %a = memref.alloc() : memref<384xbf16, 1>
          air.execute_terminator %a : memref<384xbf16, 1>
        }
        %g = scf.for %r = %c0 to %c5 step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 2)>(%r)
          %gi = air.channel.get async [%tok] @in[] (%buf[%off, %c0] [2, 32] [32, 1]) : (memref<384xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = air.channel.put async [%g] @out[] (%buf[0] [256] [1]) : (memref<384xbf16, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<384xbf16, 1>
        }
      }
    }
    return
  }
}

// -----

// The same slices, each sent on in its own trip: every access is one slice
// wide, and the buffer holds one.

// CHECK-LABEL: func.func @wrapped_rows_per_trip
// CHECK: memref.alloc() {air.shrinkage = true} : memref<64xbf16, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @wrapped_rows_per_trip() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %c0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c5 = arith.constant 5 : index
        %t, %buf = air.execute -> (memref<384xbf16, 1>) {
          %a = memref.alloc() : memref<384xbf16, 1>
          air.execute_terminator %a : memref<384xbf16, 1>
        }
        %g = scf.for %r = %c0 to %c5 step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 2)>(%r)
          %gi = air.channel.get async [%tok] @in[] (%buf[%off, %c0] [2, 32] [32, 1]) : (memref<384xbf16, 1>)
          scf.yield %gi : !air.async.token
        }
        %p = scf.for %r = %c0 to %c5 step %c1_0 iter_args(%tok = %t) -> (!air.async.token) {
          %off = affine.apply affine_map<(d0) -> (d0 * 2)>(%r)
          %pi = air.channel.put async [%tok] @out[] (%buf[%off, %c0] [2, 32] [32, 1]) : (memref<384xbf16, 1>)
          scf.yield %pi : !air.async.token
        }
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<384xbf16, 1>
        }
      }
    }
    return
  }
}
