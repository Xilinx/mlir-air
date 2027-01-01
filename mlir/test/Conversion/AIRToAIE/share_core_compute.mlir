//===- share_core_compute.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="device=npu2 row-offset=2 col-offset=0" -split-input-file | FileCheck %s

// Two cores run the same loop over their own buffers: one shared func over
// default-memory-space memrefs, called from both with cast operands. The lock
// stays in the core.

// CHECK-LABEL: aie.device(npu2) @same
// CHECK:     aie.core
// CHECK-NOT: scf.for
// CHECK:       aie.use_lock
// CHECK:       memref.memory_space_cast
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:       aie.use_lock
// CHECK:     aie.core
// CHECK-NOT: scf.for
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<16xi32>, %{{.*}}: memref<16xi32>)
// The func exists only to lower the region once; LLVM inlines it back and
// drops it.
// CHECK-SAME:  attributes {llvm.always_inline, llvm.linkage = #llvm.linkage<internal>}
// CHECK:       arith.constant 2 : i32
// CHECK:       scf.for
aie.device(npu2) @same {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %b0 = aie.buffer(%t02) {sym_name = "b0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %b1 = aie.buffer(%t03) {sym_name = "b1"} : memref<16xi32, 2 : i32>
  %l0 = aie.lock(%t02, 0)
  %l1 = aie.lock(%t03, 0)
  %c0 = aie.core(%t02) {
    %n1 = arith.constant 1 : i32
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    aie.use_lock(%l0, AcquireGreaterEqual, %n1)
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b0[%i] : memref<16xi32, 2 : i32>
    }
    aie.use_lock(%l0, Release, %n1)
    aie.end
  }
  %c1 = aie.core(%t03) {
    %n1 = arith.constant 1 : i32
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    aie.use_lock(%l1, AcquireGreaterEqual, %n1)
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a1[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b1[%i] : memref<16xi32, 2 : i32>
    }
    aie.use_lock(%l1, Release, %n1)
    aie.end
  }
}

// -----

// Specialization folded the two cores to different constants: nothing to share,
// so both loops stay where they are and no func is made.

// CHECK-LABEL: aie.device(npu2) @specialized
// CHECK-NOT: __air_core_compute_shared
// CHECK-NOT: func.func
// CHECK-NOT: func.call
// CHECK: arith.constant 2 : i32
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK: arith.constant 3 : i32
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @specialized {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %k = arith.constant 2 : i32
    scf.for %i = %lo to %hi step %one {
      memref.store %k, %a0[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %k = arith.constant 3 : i32
    scf.for %i = %lo to %hi step %one {
      memref.store %k, %a1[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// The loop reads a strided view, which a call cannot pass as a bare pointer,
// so the cores keep their loops.

// CHECK-LABEL: aie.device(npu2) @strided
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @strided {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<32xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<32xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %v = memref.subview %a0[0] [16] [2] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[2]>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%i] : memref<16xi32, strided<[2]>, 2 : i32>
      memref.store %x, %v[%i] : memref<16xi32, strided<[2]>, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %v = memref.subview %a1[0] [16] [2] : memref<32xi32, 2 : i32> to memref<16xi32, strided<[2]>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%i] : memref<16xi32, strided<[2]>, 2 : i32>
      memref.store %x, %v[%i] : memref<16xi32, strided<[2]>, 2 : i32>
    }
    aie.end
  }
}

// -----

// The loop carries a 2-d vector, which would cross a call as an LLVM array:
// the cores keep their loops.

// CHECK-LABEL: aie.device(npu2) @vector_2d
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @vector_2d {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<4x8xf32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<4x8xf32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f32
    %z = arith.constant dense<0.0> : vector<4x8xf32>
    %r = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (vector<4x8xf32>) {
      %x = vector.transfer_read %a0[%lo, %lo], %f0 : memref<4x8xf32, 2 : i32>, vector<4x8xf32>
      %y = arith.addf %acc, %x : vector<4x8xf32>
      scf.yield %y : vector<4x8xf32>
    }
    vector.transfer_write %r, %a0[%lo, %lo] : vector<4x8xf32>, memref<4x8xf32, 2 : i32>
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f32
    %z = arith.constant dense<0.0> : vector<4x8xf32>
    %r = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (vector<4x8xf32>) {
      %x = vector.transfer_read %a1[%lo, %lo], %f0 : memref<4x8xf32, 2 : i32>, vector<4x8xf32>
      %y = arith.addf %acc, %x : vector<4x8xf32>
      scf.yield %y : vector<4x8xf32>
    }
    vector.transfer_write %r, %a1[%lo, %lo] : vector<4x8xf32>, memref<4x8xf32, 2 : i32>
    aie.end
  }
}

// -----

// The outer loop holds locks, so it stays in the core; the lock-free loop
// inside it is shared. Its result flows back out of the call.

// CHECK-LABEL: aie.device(npu2) @nested
// CHECK:     aie.core
// CHECK:       scf.for
// CHECK:         aie.use_lock
// CHECK:         %[[S0:.*]] = func.call @__air_core_compute_shared_0
// CHECK:         memref.store %[[S0]]
// CHECK:         aie.use_lock
// CHECK:     aie.core
// CHECK:         func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0({{.*}}) -> i32
// CHECK:       %[[R:.*]] = scf.for {{.*}} -> (i32)
// CHECK:       return %[[R]] : i32
aie.device(npu2) @nested {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %l0 = aie.lock(%t02, 0)
  %l1 = aie.lock(%t03, 0)
  %c0 = aie.core(%t02) {
    %n1 = arith.constant 1 : i32
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %z = arith.constant 0 : i32
    scf.for %j = %lo to %hi step %one {
      aie.use_lock(%l0, AcquireGreaterEqual, %n1)
      %s = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (i32) {
        %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
        %n = arith.addi %acc, %v : i32
        scf.yield %n : i32
      }
      memref.store %s, %a0[%j] : memref<16xi32, 2 : i32>
      aie.use_lock(%l0, Release, %n1)
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %n1 = arith.constant 1 : i32
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %z = arith.constant 0 : i32
    scf.for %j = %lo to %hi step %one {
      aie.use_lock(%l1, AcquireGreaterEqual, %n1)
      %s = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (i32) {
        %v = memref.load %a1[%i] : memref<16xi32, 2 : i32>
        %n = arith.addi %acc, %v : i32
        scf.yield %n : i32
      }
      memref.store %s, %a1[%j] : memref<16xi32, 2 : i32>
      aie.use_lock(%l1, Release, %n1)
    }
    aie.end
  }
}

// -----

// The second loop reads the first loop's result. Both are shared; the second
// call takes the first call's result.

// CHECK-LABEL: aie.device(npu2) @chained
// CHECK:     aie.core
// CHECK:       %[[S:.*]] = func.call @__air_core_compute_shared_0
// CHECK:       func.call @__air_core_compute_shared_1({{.*}}%[[S]]
// CHECK:     aie.core
// CHECK:       %[[T:.*]] = func.call @__air_core_compute_shared_0
// CHECK:       func.call @__air_core_compute_shared_1({{.*}}%[[T]]
aie.device(npu2) @chained {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %z = arith.constant 0 : i32
    %sum = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (i32) {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %n = arith.addi %acc, %v : i32
      scf.yield %n : i32
    }
    scf.for %i = %lo to %hi step %one {
      memref.store %sum, %a0[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %z = arith.constant 0 : i32
    %sum = scf.for %i = %lo to %hi step %one iter_args(%acc = %z) -> (i32) {
      %v = memref.load %a1[%i] : memref<16xi32, 2 : i32>
      %n = arith.addi %acc, %v : i32
      scf.yield %n : i32
    }
    scf.for %i = %lo to %hi step %one {
      memref.store %sum, %a1[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// The region returns a memref: the call returns it in the default memory space
// and it is cast back for the core's store.

// CHECK-LABEL: aie.device(npu2) @memref_result
// CHECK:     aie.core
// CHECK:       %[[R:.*]] = func.call @__air_core_compute_shared_0({{.*}}) : ({{.*}}) -> memref<16xi32>
// CHECK:       %[[C:.*]] = memref.memory_space_cast %[[R]] : memref<16xi32> to memref<16xi32, 2 : i32>
// CHECK:       memref.store %{{.*}}, %[[C]]
aie.device(npu2) @memref_result {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %b0 = aie.buffer(%t02) {sym_name = "b0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %b1 = aie.buffer(%t03) {sym_name = "b1"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %p = arith.constant true
    %r = scf.if %p -> (memref<16xi32, 2 : i32>) {
      scf.yield %a0 : memref<16xi32, 2 : i32>
    } else {
      scf.yield %b0 : memref<16xi32, 2 : i32>
    }
    %i = arith.constant 0 : index
    %x = arith.constant 1 : i32
    memref.store %x, %r[%i] : memref<16xi32, 2 : i32>
    aie.end
  }
  %c1 = aie.core(%t03) {
    %p = arith.constant true
    %r = scf.if %p -> (memref<16xi32, 2 : i32>) {
      scf.yield %a1 : memref<16xi32, 2 : i32>
    } else {
      scf.yield %b1 : memref<16xi32, 2 : i32>
    }
    %i = arith.constant 0 : index
    %x = arith.constant 1 : i32
    memref.store %x, %r[%i] : memref<16xi32, 2 : i32>
    aie.end
  }
}

// -----

// A shared loop that calls a declaration keeping the memory space: inside the
// shared func the default-space operand is cast back for the call.

// CHECK-LABEL: aie.device(npu2) @external_call
// CHECK:     func.func private @__air_core_compute_shared_0(%[[ARG:[^:]*]]: memref<16xi32>)
// CHECK:       scf.for
// CHECK:         %[[CAST:.*]] = memref.memory_space_cast %[[ARG]] : memref<16xi32> to memref<16xi32, 2 : i32>
// CHECK:         func.call @ext(%[[CAST]]) : (memref<16xi32, 2 : i32>) -> ()
aie.device(npu2) @external_call {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  func.func private @ext(memref<16xi32, 2 : i32>)
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      func.call @ext(%a0) : (memref<16xi32, 2 : i32>) -> ()
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      func.call @ext(%a1) : (memref<16xi32, 2 : i32>) -> ()
    }
    aie.end
  }
}

// -----

// A loop that calls a func with a body stays in the core: sharing it would make
// that func's arguments the shared func's, voiding its noalias for every call.

// CHECK-LABEL: aie.device(npu2) @defined_callee
// CHECK-NOT: __air_core_compute_shared
// CHECK:     aie.core
// CHECK-NOT: __air_core_compute_shared
// CHECK:       scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK:         func.call @body
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @defined_callee {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  func.func private @body(%m: memref<16xi32, 2 : i32> {llvm.noalias}) {
    return
  }
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      func.call @body(%a0) : (memref<16xi32, 2 : i32>) -> ()
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 4 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      func.call @body(%a1) : (memref<16xi32, 2 : i32>) -> ()
    }
    aie.end
  }
}

// -----

// A loop that names a symbol stays in the core: the symbol could name an
// object each core has its own copy of.

// CHECK-LABEL: aie.device(npu2) @symbol_ref
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK: memref.get_global @lut
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @symbol_ref {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  memref.global "private" constant @lut : memref<16xi32> = dense<7>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      %g = memref.get_global @lut : memref<16xi32>
      %x = memref.load %g[%i] : memref<16xi32>
      memref.store %x, %a0[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    scf.for %i = %lo to %hi step %one {
      %g = memref.get_global @lut : memref<16xi32>
      %x = memref.load %g[%i] : memref<16xi32>
      memref.store %x, %a1[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// From a herd: every tile runs the same loop, so after cloning into the cores
// the loop is shared.

// CHECK-LABEL: aie.device(npu2) @h
// CHECK:     aie.core
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     aie.core
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<16xi32>)
// CHECK:   func.func @herd_uniform
module {
  func.func @herd_uniform() {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) {
      %lo = arith.constant 0 : index
      %hi = arith.constant 16 : index
      %one = arith.constant 1 : index
      %k = arith.constant 7 : i32
      %buf = memref.alloc() : memref<16xi32, 2 : i32>
      scf.for %i = %lo to %hi step %one {
        memref.store %k, %buf[%i] : memref<16xi32, 2 : i32>
      }
      memref.dealloc %buf : memref<16xi32, 2 : i32>
    }
    return
  }
}

// -----

// From a herd whose loop stores the tile's column: each core folds it to its
// own constant, so the cores keep their own loops.

// CHECK-LABEL: aie.device(npu2) @h
// CHECK-NOT: __air_core_compute_shared
// CHECK:   func.func @herd_by_tile
// CHECK-NOT: __air_core_compute_shared
module {
  func.func @herd_by_tile() {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    air.herd @h tile (%x, %y) in (%sx=%c2, %sy=%c1) {
      %lo = arith.constant 0 : index
      %hi = arith.constant 16 : index
      %one = arith.constant 1 : index
      %col = arith.index_cast %x : index to i32
      %buf = memref.alloc() : memref<16xi32, 2 : i32>
      scf.for %i = %lo to %hi step %one {
        memref.store %col, %buf[%i] : memref<16xi32, 2 : i32>
      }
      memref.dealloc %buf : memref<16xi32, 2 : i32>
    }
    return
  }
}

// -----

// The cores widen a bf16 scalar before the loop that multiplies with it: the
// shared func takes the bf16 and widens it itself, so that the multiply still
// reads as one of bf16 values (a bf16 MAC, not an emulated f32 multiply).

// CHECK-LABEL: aie.device(npu2) @widened
// CHECK:     aie.core
// CHECK:       %[[L:.*]] = memref.load
// CHECK:       func.call @__air_core_compute_shared_0(%{{.*}}, %[[L]]) : (memref<64xf32>, bf16) -> ()
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<64xf32>, %[[S:[a-z0-9]+]]: bf16)
// CHECK:       %[[W:.*]] = arith.extf %[[S]] : bf16 to f32
// CHECK:       scf.for
// CHECK:         vector.broadcast %[[W]]
aie.device(npu2) @widened {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %s0 = aie.buffer(%t02) {sym_name = "s0"} : memref<16xbf16, 2 : i32>
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<64xf32, 2 : i32>
  %s1 = aie.buffer(%t03) {sym_name = "s1"} : memref<16xbf16, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<64xf32, 2 : i32>
  %c0 = aie.core(%t02) {
    %z = arith.constant 0 : index
    %hi = arith.constant 64 : index
    %st = arith.constant 16 : index
    %pad = arith.constant 0.0 : f32
    %s = memref.load %s0[%z] : memref<16xbf16, 2 : i32>
    %w = arith.extf %s : bf16 to f32
    scf.for %i = %z to %hi step %st {
      %v = vector.transfer_read %a0[%i], %pad {in_bounds = [true]} : memref<64xf32, 2 : i32>, vector<16xf32>
      %b = vector.broadcast %w : f32 to vector<16xf32>
      %p = arith.mulf %v, %b : vector<16xf32>
      vector.transfer_write %p, %a0[%i] {in_bounds = [true]} : vector<16xf32>, memref<64xf32, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %z = arith.constant 0 : index
    %hi = arith.constant 64 : index
    %st = arith.constant 16 : index
    %pad = arith.constant 0.0 : f32
    %s = memref.load %s1[%z] : memref<16xbf16, 2 : i32>
    %w = arith.extf %s : bf16 to f32
    scf.for %i = %z to %hi step %st {
      %v = vector.transfer_read %a1[%i], %pad {in_bounds = [true]} : memref<64xf32, 2 : i32>, vector<16xf32>
      %b = vector.broadcast %w : f32 to vector<16xf32>
      %p = arith.mulf %v, %b : vector<16xf32>
      vector.transfer_write %p, %a1[%i] {in_bounds = [true]} : vector<16xf32>, memref<64xf32, 2 : i32>
    }
    aie.end
  }
}

// -----

// A core runs the loop twice, over buffers of its own: the func is kept out of
// line, one body for both calls, and each argument is noalias.

// CHECK-LABEL: aie.device(npu2) @twice
// CHECK:     aie.core
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<16xi32> {llvm.noalias}, %{{.*}}: memref<16xi32> {llvm.noalias})
// CHECK-SAME:  attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline}
aie.device(npu2) @twice {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %b0 = aie.buffer(%t02) {sym_name = "b0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t02) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %b1 = aie.buffer(%t02) {sym_name = "b1"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b0[%i] : memref<16xi32, 2 : i32>
    }
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a1[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b1[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// The second call reads and writes one buffer, through a view: its arguments
// alias, so neither is noalias.

// CHECK-LABEL: aie.device(npu2) @twice_in_place
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<16xi32>, %{{.*}}: memref<16xi32>)
// CHECK-SAME:  attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline}
aie.device(npu2) @twice_in_place {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %b0 = aie.buffer(%t02) {sym_name = "b0"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b0[%i] : memref<16xi32, 2 : i32>
    }
    %r = memref.reinterpret_cast %b0 to offset: [0], sizes: [16], strides: [1] : memref<16xi32, 2 : i32> to memref<16xi32, strided<[1]>, 2 : i32>
    %b0v = memref.cast %r : memref<16xi32, strided<[1]>, 2 : i32> to memref<16xi32, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %b0v[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b0[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// The second call's second argument is a0 or b0, chosen by an scf.if: it may
// be the first, so neither is noalias.

// CHECK-LABEL: aie.device(npu2) @twice_through_if
// CHECK:     func.func private @__air_core_compute_shared_0(%{{.*}}: memref<16xi32>, %{{.*}}: memref<16xi32>)
// CHECK-SAME:  attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline}
aie.device(npu2) @twice_through_if {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %b0 = aie.buffer(%t02) {sym_name = "b0"} : memref<16xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 16 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    %p = arith.constant true
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %b0[%i] : memref<16xi32, 2 : i32>
    }
    %r = scf.if %p -> (memref<16xi32, 2 : i32>) {
      scf.yield %a0 : memref<16xi32, 2 : i32>
    } else {
      scf.yield %b0 : memref<16xi32, 2 : i32>
    }
    scf.for %i = %lo to %hi step %one {
      %v = memref.load %a0[%i] : memref<16xi32, 2 : i32>
      %w = arith.muli %v, %two : i32
      memref.store %w, %r[%i] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// A core runs the same kernel call twice, each under an scf.if (no loop, a few
// ops): the shared func is inlined back, since each out-of-line call would cost
// more than the body.

// CHECK-LABEL: aie.device(npu2) @twice_small
// CHECK:     aie.core
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0
// CHECK-SAME:  attributes {llvm.always_inline, llvm.linkage = #llvm.linkage<internal>}
// CHECK-NOT:   llvm.no_inline
aie.device(npu2) @twice_small {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t02) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  func.func private @ext(memref<16xi32, 2 : i32>)
  %c0 = aie.core(%t02) {
    %p = arith.constant true
    scf.if %p {
      func.call @ext(%a0) : (memref<16xi32, 2 : i32>) -> ()
    }
    scf.if %p {
      func.call @ext(%a1) : (memref<16xi32, 2 : i32>) -> ()
    }
    aie.end
  }
}

// -----

// The size limit: a loop-free body of 16 ops (an scf.if over a load, nine addi
// and a store, with its casts) is inlined though a core runs it twice ...

// CHECK-LABEL: aie.device(npu2) @twice_16_ops
// CHECK:     func.func private @__air_core_compute_shared_0
// CHECK-SAME:  attributes {llvm.always_inline, llvm.linkage = #llvm.linkage<internal>}
aie.device(npu2) @twice_16_ops {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t02) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %c0core = aie.core(%t02) {
    %p = arith.constant true
    %c0 = arith.constant 0 : index
    scf.if %p {
      %v0 = memref.load %a0[%c0] : memref<16xi32, 2 : i32>
      %v1 = arith.addi %v0, %v0 : i32
      %v2 = arith.addi %v1, %v1 : i32
      %v3 = arith.addi %v2, %v2 : i32
      %v4 = arith.addi %v3, %v3 : i32
      %v5 = arith.addi %v4, %v4 : i32
      %v6 = arith.addi %v5, %v5 : i32
      %v7 = arith.addi %v6, %v6 : i32
      %v8 = arith.addi %v7, %v7 : i32
      %v9 = arith.addi %v8, %v8 : i32
      memref.store %v9, %a0[%c0] : memref<16xi32, 2 : i32>
    }
    scf.if %p {
      %v0 = memref.load %a1[%c0] : memref<16xi32, 2 : i32>
      %v1 = arith.addi %v0, %v0 : i32
      %v2 = arith.addi %v1, %v1 : i32
      %v3 = arith.addi %v2, %v2 : i32
      %v4 = arith.addi %v3, %v3 : i32
      %v5 = arith.addi %v4, %v4 : i32
      %v6 = arith.addi %v5, %v5 : i32
      %v7 = arith.addi %v6, %v6 : i32
      %v8 = arith.addi %v7, %v7 : i32
      %v9 = arith.addi %v8, %v8 : i32
      memref.store %v9, %a1[%c0] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// ... and one of 17 ops (ten addi) is kept out of line.

// CHECK-LABEL: aie.device(npu2) @twice_17_ops
// CHECK:     func.func private @__air_core_compute_shared_0
// CHECK-SAME:  attributes {llvm.linkage = #llvm.linkage<internal>, llvm.no_inline}
aie.device(npu2) @twice_17_ops {
  %t02 = aie.tile(0, 2)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<16xi32, 2 : i32>
  %a1 = aie.buffer(%t02) {sym_name = "a1"} : memref<16xi32, 2 : i32>
  %c0core = aie.core(%t02) {
    %p = arith.constant true
    %c0 = arith.constant 0 : index
    scf.if %p {
      %v0 = memref.load %a0[%c0] : memref<16xi32, 2 : i32>
      %v1 = arith.addi %v0, %v0 : i32
      %v2 = arith.addi %v1, %v1 : i32
      %v3 = arith.addi %v2, %v2 : i32
      %v4 = arith.addi %v3, %v3 : i32
      %v5 = arith.addi %v4, %v4 : i32
      %v6 = arith.addi %v5, %v5 : i32
      %v7 = arith.addi %v6, %v6 : i32
      %v8 = arith.addi %v7, %v7 : i32
      %v9 = arith.addi %v8, %v8 : i32
      %v10 = arith.addi %v9, %v9 : i32
      memref.store %v10, %a0[%c0] : memref<16xi32, 2 : i32>
    }
    scf.if %p {
      %v0 = memref.load %a1[%c0] : memref<16xi32, 2 : i32>
      %v1 = arith.addi %v0, %v0 : i32
      %v2 = arith.addi %v1, %v1 : i32
      %v3 = arith.addi %v2, %v2 : i32
      %v4 = arith.addi %v3, %v3 : i32
      %v5 = arith.addi %v4, %v4 : i32
      %v6 = arith.addi %v5, %v5 : i32
      %v7 = arith.addi %v6, %v6 : i32
      %v8 = arith.addi %v7, %v7 : i32
      %v9 = arith.addi %v8, %v8 : i32
      %v10 = arith.addi %v9, %v9 : i32
      memref.store %v10, %a1[%c0] : memref<16xi32, 2 : i32>
    }
    aie.end
  }
}

// -----

// Each core's loop reads and writes a view of its buffer that drops the
// buffer's leading unit dims: the view's strided layout is the identity's
// (strides 8 and 1, offset 0), so it crosses the call as a plain memref<2x8>.
// One shared func; each core casts its view to the identity layout, then to
// the default memory space.

// CHECK-LABEL: aie.device(npu2) @contiguous_view
// CHECK:     aie.core
// CHECK-NOT: scf.for
// CHECK:       %[[V0:.*]] = memref.subview
// CHECK:       %[[C0:.*]] = memref.cast %[[V0]] : memref<2x8xi32, strided<[8, 1]>, 2 : i32> to memref<2x8xi32, 2 : i32>
// CHECK:       %[[S0:.*]] = memref.memory_space_cast %[[C0]]
// CHECK:       func.call @__air_core_compute_shared_0(%[[S0]]) : (memref<2x8xi32>) -> ()
// CHECK:     aie.core
// CHECK-NOT: scf.for
// CHECK:       func.call @__air_core_compute_shared_0
// CHECK:     func.func private @__air_core_compute_shared_0(%[[A:.*]]: memref<2x8xi32>)
// CHECK:       %[[B:.*]] = memref.cast %[[A]] : memref<2x8xi32> to memref<2x8xi32, strided<[8, 1]>>
// CHECK:       scf.for
// CHECK:         memref.load %[[B]]
aie.device(npu2) @contiguous_view {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<1x1x2x8xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<1x1x2x8xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 8 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    %v = memref.subview %a0[0, 0, 0, 0] [1, 1, 2, 8] [1, 1, 1, 1] : memref<1x1x2x8xi32, 2 : i32> to memref<2x8xi32, strided<[8, 1]>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%one, %i] : memref<2x8xi32, strided<[8, 1]>, 2 : i32>
      %y = arith.muli %x, %two : i32
      memref.store %y, %v[%lo, %i] : memref<2x8xi32, strided<[8, 1]>, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 8 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : i32
    %v = memref.subview %a1[0, 0, 0, 0] [1, 1, 2, 8] [1, 1, 1, 1] : memref<1x1x2x8xi32, 2 : i32> to memref<2x8xi32, strided<[8, 1]>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%one, %i] : memref<2x8xi32, strided<[8, 1]>, 2 : i32>
      %y = arith.muli %x, %two : i32
      memref.store %y, %v[%lo, %i] : memref<2x8xi32, strided<[8, 1]>, 2 : i32>
    }
    aie.end
  }
}

// -----

// The view starts 8 elements into the buffer. A call passes the buffer's
// base pointer, which would lose the offset, so the cores keep their loops.

// CHECK-LABEL: aie.device(npu2) @offset_view
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
// CHECK: scf.for
// CHECK-NOT: __air_core_compute_shared
aie.device(npu2) @offset_view {
  %t02 = aie.tile(0, 2)
  %t03 = aie.tile(0, 3)
  %a0 = aie.buffer(%t02) {sym_name = "a0"} : memref<1x2x8xi32, 2 : i32>
  %a1 = aie.buffer(%t03) {sym_name = "a1"} : memref<1x2x8xi32, 2 : i32>
  %c0 = aie.core(%t02) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 8 : index
    %one = arith.constant 1 : index
    %v = memref.subview %a0[0, 1, 0] [1, 1, 8] [1, 1, 1] : memref<1x2x8xi32, 2 : i32> to memref<8xi32, strided<[1], offset: 8>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%i] : memref<8xi32, strided<[1], offset: 8>, 2 : i32>
      memref.store %x, %v[%i] : memref<8xi32, strided<[1], offset: 8>, 2 : i32>
    }
    aie.end
  }
  %c1 = aie.core(%t03) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 8 : index
    %one = arith.constant 1 : index
    %v = memref.subview %a1[0, 1, 0] [1, 1, 8] [1, 1, 1] : memref<1x2x8xi32, 2 : i32> to memref<8xi32, strided<[1], offset: 8>, 2 : i32>
    scf.for %i = %lo to %hi step %one {
      %x = memref.load %v[%i] : memref<8xi32, strided<[1], offset: 8>, 2 : i32>
      memref.store %x, %v[%i] : memref<8xi32, strided<[1], offset: 8>, 2 : i32>
    }
    aie.end
  }
}
