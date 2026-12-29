//===- shrink_memref_sizes_by_access_overlap.mlir --------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-shrink-memref-sizes-by-access -split-input-file | FileCheck %s

// The get has an inner extent (32) larger than its outer stride (16), so the
// slots overlap and the last one ends at element 3 * 16 + 31 = 79. The
// buffer keeps all 80 elements even though the put reads only 64.

// CHECK-LABEL: func.func @overlap_1d
// CHECK: memref.alloc() : memref<80xi8, 1>
// CHECK-NOT: memref<64xi8, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @overlap_1d() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %t, %buf = air.execute -> (memref<80xi8, 1>) {
          %a = memref.alloc() : memref<80xi8, 1>
          air.execute_terminator %a : memref<80xi8, 1>
        }
        %g = air.channel.get async [%t] @in[] (%buf[0, 0] [4, 32] [16, 1]) : (memref<80xi8, 1>)
        %p = air.channel.put async [%g] @out[] (%buf[0] [64] [1]) : (memref<80xi8, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<80xi8, 1>
        }
      }
    }
    return
  }
}

// -----

// The same on a 2-D buffer: three slots of two rows each, one row apart. The
// last slot ends in row 3, so the buffer keeps 4 of its 8 rows, not the 3
// that stride * size gives.

// CHECK-LABEL: func.func @overlap_2d
// CHECK: memref.alloc() {air.shrinkage = true} : memref<4x16xi8, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @overlap_2d() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %t, %buf = air.execute -> (memref<8x16xi8, 1>) {
          %a = memref.alloc() : memref<8x16xi8, 1>
          air.execute_terminator %a : memref<8x16xi8, 1>
        }
        %g = air.channel.get async [%t] @in[] (%buf[0, 0, 0] [3, 2, 16] [16, 16, 1]) : (memref<8x16xi8, 1>)
        %p = air.channel.put async [%g] @out[] (%buf[0, 0] [2, 16] [16, 1]) : (memref<8x16xi8, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<8x16xi8, 1>
        }
      }
    }
    return
  }
}

// -----

// The slots overlap within a row: four slots of 32 elements, 16 apart, in rows
// of 128. The last one ends at element 79, so the row keeps all 128 elements;
// only the row count shrinks.

// CHECK-LABEL: func.func @overlap_inner
// CHECK: memref.alloc() {air.shrinkage = true} : memref<1x128xi8, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @overlap_inner() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %t, %buf = air.execute -> (memref<8x128xi8, 1>) {
          %a = memref.alloc() : memref<8x128xi8, 1>
          air.execute_terminator %a : memref<8x128xi8, 1>
        }
        %g = air.channel.get async [%t] @in[] (%buf[0, 0] [4, 32] [16, 1]) : (memref<8x128xi8, 1>)
        %p = air.channel.put async [%g] @out[] (%buf[0, 0] [1, 64] [128, 1]) : (memref<8x128xi8, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<8x128xi8, 1>
        }
      }
    }
    return
  }
}

// -----

// A shrunk alloc keeps the original's attributes, here the memtile column it
// is pinned to, whether or not it is wrapped in an air.execute.

// CHECK-LABEL: func.func @keep_attrs_execute
// CHECK: memref.alloc() {air.memtile_col = 2 : i32, air.shrinkage = true} : memref<64xi8, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @keep_attrs_execute() {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l) in (%ls=%c1) {
      %1 = air.segment @seg async {
        %t, %buf = air.execute -> (memref<128xi8, 1>) {
          %a = memref.alloc() {air.memtile_col = 2 : i32} : memref<128xi8, 1>
          air.execute_terminator %a : memref<128xi8, 1>
        }
        %g = air.channel.get async [%t] @in[] (%buf[0] [64] [1]) : (memref<128xi8, 1>)
        %p = air.channel.put async [%g] @out[] (%buf[0] [64] [1]) : (memref<128xi8, 1>)
        %4 = air.execute [%p] {
          memref.dealloc %buf : memref<128xi8, 1>
        }
      }
    }
    return
  }
}

// -----

// CHECK-LABEL: func.func @keep_attrs_plain
// CHECK: memref.alloc() {air.memtile_col = 1 : i32, air.shrinkage = true} : memref<64xi8, 1>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @keep_attrs_plain() {
    %c1 = arith.constant 1 : index
    air.launch (%l) in (%ls=%c1) {
      air.segment @seg {
        %buf = memref.alloc() {air.memtile_col = 1 : i32} : memref<128xi8, 1>
        air.channel.get @in[] (%buf[0] [64] [1]) : (memref<128xi8, 1>)
        air.channel.put @out[] (%buf[0] [64] [1]) : (memref<128xi8, 1>)
        memref.dealloc %buf : memref<128xi8, 1>
      }
    }
    return
  }
}
