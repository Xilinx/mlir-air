//===- copy_to_dma_cast.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-copy-to-dma -split-input-file | FileCheck %s

// A linalg.copy that converts element types: a DMA of the unconverted
// elements into an L1 staging buffer, then the conversion in L1 with vector
// ops, 32 lanes for integer to integer.

// CHECK-LABEL: func.func @extsi_into_l1
// CHECK: air.herd
// CHECK: %[[DST:.*]] = memref.alloc() : memref<64xi16, 2>
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<64xi8, 2>
// CHECK: air.dma_memcpy_nd (%[[STAGE]][] [] [], %{{.*}}[] [] []) {{.*}} : (memref<64xi8, 2>, memref<64xi8>)
// CHECK: scf.for %[[I:.*]] = %c0 to %c64 step %c32
// CHECK:   %[[V:.*]] = vector.transfer_read %[[STAGE]][%[[I]]], %{{.*}} {in_bounds = [true]} : memref<64xi8, 2>, vector<32xi8>
// CHECK:   %[[W:.*]] = arith.extsi %[[V]] : vector<32xi8> to vector<32xi16>
// CHECK:   vector.transfer_write %[[W]], %[[DST]][%[[I]]] {in_bounds = [true]} : vector<32xi16>, memref<64xi16, 2>
// CHECK: memref.dealloc %[[STAGE]]
// CHECK-NOT: linalg.copy
func.func @extsi_into_l1(%arg0: memref<64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<64xi8> {
    %l1 = memref.alloc() : memref<64xi16, 2>
    linalg.copy {cast = #linalg.type_fn<cast_signed>} ins(%a : memref<64xi8>) outs(%l1 : memref<64xi16, 2>)
    memref.dealloc %l1 : memref<64xi16, 2>
  }
  return
}

// -----

// CHECK-LABEL: func.func @extui_into_l1
// CHECK: arith.extui %{{.*}} : vector<32xi8> to vector<32xi16>
// CHECK-NOT: arith.extsi
func.func @extui_into_l1(%arg0: memref<64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<64xi8> {
    %l1 = memref.alloc() : memref<64xi16, 2>
    linalg.copy {cast = #linalg.type_fn<cast_unsigned>} ins(%a : memref<64xi8>) outs(%l1 : memref<64xi16, 2>)
    memref.dealloc %l1 : memref<64xi16, 2>
  }
  return
}

// -----

// A zero extension to 32 bits: a sign extension masked to the source width.

// CHECK-LABEL: func.func @extui_to_i32
// CHECK: %[[M:.*]] = arith.constant dense<255> : vector<32xi32>
// CHECK: %[[E:.*]] = arith.extsi %{{.*}} : vector<32xi8> to vector<32xi32>
// CHECK: arith.andi %[[E]], %[[M]] : vector<32xi32>
// CHECK-NOT: arith.extui
func.func @extui_to_i32(%arg0: memref<64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<64xi8> {
    %l1 = memref.alloc() : memref<64xi32, 2>
    linalg.copy {cast = #linalg.type_fn<cast_unsigned>} ins(%a : memref<64xi8>) outs(%l1 : memref<64xi32, 2>)
    memref.dealloc %l1 : memref<64xi32, 2>
  }
  return
}

// -----

// Out of L1: converted in L1 first, 16 lanes for floats, then the DMA.

// CHECK-LABEL: func.func @truncf_out_of_l1
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<32xf32, 2>
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<32xbf16, 2>
// CHECK: scf.for %[[I:.*]] = %c0 to %c32 step %c16
// CHECK:   %[[V:.*]] = vector.transfer_read %[[SRC]][%[[I]]], %{{.*}} : memref<32xf32, 2>, vector<16xf32>
// CHECK:   %[[W:.*]] = arith.truncf %[[V]] : vector<16xf32> to vector<16xbf16>
// CHECK:   vector.transfer_write %[[W]], %[[STAGE]][%[[I]]]
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %[[STAGE]][] [] []) {{.*}} : (memref<32xbf16>, memref<32xbf16, 2>)
// CHECK: memref.dealloc %[[STAGE]]
func.func @truncf_out_of_l1(%arg0: memref<32xbf16>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<32xbf16> {
    %l1 = memref.alloc() : memref<32xf32, 2>
    linalg.copy ins(%l1 : memref<32xf32, 2>) outs(%a : memref<32xbf16>)
    memref.dealloc %l1 : memref<32xf32, 2>
  }
  return
}

// -----

// An innermost dim that is not a multiple of the lanes: converted one element
// at a time.

// CHECK-LABEL: func.func @partial_vector
// CHECK: %[[DST:.*]] = memref.alloc() : memref<40xi16, 2>
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<40xi8, 2>
// CHECK: air.dma_memcpy_nd (%[[STAGE]][] [] [], %{{.*}}[] [] [])
// CHECK: scf.for %[[I:.*]] = %c0 to %c40 step %c1
// CHECK:   %[[V:.*]] = memref.load %[[STAGE]][%[[I]]] : memref<40xi8, 2>
// CHECK:   %[[W:.*]] = arith.extsi %[[V]] : i8 to i16
// CHECK:   memref.store %[[W]], %[[DST]][%[[I]]] : memref<40xi16, 2>
// CHECK-NOT: vector.transfer_read
// CHECK-NOT: linalg.copy
func.func @partial_vector(%arg0: memref<40xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<40xi8> {
    %l1 = memref.alloc() : memref<40xi16, 2>
    linalg.copy {cast = #linalg.type_fn<cast_signed>} ins(%a : memref<40xi8>) outs(%l1 : memref<40xi16, 2>)
    memref.dealloc %l1 : memref<40xi16, 2>
  }
  return
}

// -----

// Outside a herd no core can convert: the copy stays, instead of becoming a
// DMA that drops the conversion.

// CHECK-LABEL: func.func @no_herd
// CHECK-NOT: air.dma_memcpy_nd
// CHECK: linalg.copy {cast = #linalg.type_fn<cast_signed>}
func.func @no_herd(%src: memref<1xi8, 1>, %dst: memref<1xi16, 2>) {
  linalg.copy {cast = #linalg.type_fn<cast_signed>}
    ins(%src : memref<1xi8, 1>) outs(%dst : memref<1xi16, 2>)
  return
}

// -----

// The same element type is still a plain DMA.

// CHECK-LABEL: func.func @same_type
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %{{.*}}[] [] []) {{.*}} : (memref<64xi8, 2>, memref<64xi8>)
// CHECK-NOT: vector.transfer_read
// CHECK-NOT: linalg.copy
func.func @same_type(%arg0: memref<64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<64xi8> {
    %l1 = memref.alloc() : memref<64xi8, 2>
    linalg.copy ins(%a : memref<64xi8>) outs(%l1 : memref<64xi8, 2>)
    memref.dealloc %l1 : memref<64xi8, 2>
  }
  return
}

// -----

// Truncation out of L1.

// CHECK-LABEL: func.func @trunci_out_of_l1
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<64xi32, 2>
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<64xi8, 2>
// CHECK: scf.for %[[I:.*]] = %c0 to %c64 step %c32
// CHECK:   %[[V:.*]] = vector.transfer_read %[[SRC]][%[[I]]], %{{.*}} : memref<64xi32, 2>, vector<32xi32>
// CHECK:   arith.trunci %[[V]] : vector<32xi32> to vector<32xi8>
// CHECK: air.dma_memcpy_nd (%{{.*}}[] [] [], %[[STAGE]][] [] []) {{.*}} : (memref<64xi8>, memref<64xi8, 2>)
func.func @trunci_out_of_l1(%arg0: memref<64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<64xi8> {
    %l1 = memref.alloc() : memref<64xi32, 2>
    linalg.copy ins(%l1 : memref<64xi32, 2>) outs(%a : memref<64xi8>)
    memref.dealloc %l1 : memref<64xi32, 2>
  }
  return
}

// -----

// Integer to float and back, 16 lanes, signed and unsigned.

// CHECK-LABEL: func.func @int_float
// CHECK: arith.uitofp %{{.*}} : vector<16xi8> to vector<16xbf16>
// CHECK: arith.fptosi %{{.*}} : vector<16xf32> to vector<16xi32>
func.func @int_float(%arg0: memref<32xi8>, %arg1: memref<32xi32>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0, %b=%arg1) : memref<32xi8>, memref<32xi32> {
    %l1 = memref.alloc() : memref<32xbf16, 2>
    linalg.copy {cast = #linalg.type_fn<cast_unsigned>} ins(%a : memref<32xi8>) outs(%l1 : memref<32xbf16, 2>)
    %l2 = memref.alloc() : memref<32xf32, 2>
    linalg.copy ins(%l2 : memref<32xf32, 2>) outs(%b : memref<32xi32>)
    memref.dealloc %l1 : memref<32xbf16, 2>
    memref.dealloc %l2 : memref<32xf32, 2>
  }
  return
}

// -----

// A 2-D copy: a loop over the rows around the vectors of each row.

// CHECK-LABEL: func.func @two_d
// CHECK: %[[DST:.*]] = memref.alloc() : memref<4x64xi16, 2>
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<4x64xi8, 2>
// CHECK: air.dma_memcpy_nd (%[[STAGE]][] [] [], %{{.*}}[] [] [])
// CHECK: scf.for %[[R:.*]] = %c0 to %c4 step %c1
// CHECK:   scf.for %[[C:.*]] = %c0 to %c64 step %c32
// CHECK:     %[[V:.*]] = vector.transfer_read %[[STAGE]][%[[R]], %[[C]]], %{{.*}} : memref<4x64xi8, 2>, vector<32xi8>
// CHECK:     %[[W:.*]] = arith.extsi %[[V]] : vector<32xi8> to vector<32xi16>
// CHECK:     vector.transfer_write %[[W]], %[[DST]][%[[R]], %[[C]]]
func.func @two_d(%arg0: memref<4x64xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<4x64xi8> {
    %l1 = memref.alloc() : memref<4x64xi16, 2>
    linalg.copy ins(%a : memref<4x64xi8>) outs(%l1 : memref<4x64xi16, 2>)
    memref.dealloc %l1 : memref<4x64xi16, 2>
  }
  return
}

// -----

// A strided innermost dim in L1: converted one element at a time, through the
// subview.

// CHECK-LABEL: func.func @strided_l1
// CHECK: %[[SUB:.*]] = memref.subview
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<32xi8, 2>
// CHECK: air.dma_memcpy_nd (%[[STAGE]][] [] [], %{{.*}}[] [] [])
// CHECK: scf.for %[[I:.*]] = %c0 to %c32 step %c1
// CHECK:   %[[V:.*]] = memref.load %[[STAGE]][%[[I]]]
// CHECK:   %[[W:.*]] = arith.extsi %[[V]] : i8 to i16
// CHECK:   memref.store %[[W]], %[[SUB]][%[[I]]]
// CHECK-NOT: vector.transfer_read
func.func @strided_l1(%arg0: memref<32xi8>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0) : memref<32xi8> {
    %l1 = memref.alloc() : memref<64xi16, 2>
    %s = memref.subview %l1[0] [32] [2] : memref<64xi16, 2> to memref<32xi16, strided<[2]>, 2>
    linalg.copy ins(%a : memref<32xi8>) outs(%s : memref<32xi16, strided<[2]>, 2>)
    memref.dealloc %l1 : memref<64xi16, 2>
  }
  return
}

// -----

// Both sides in L1: core code already, left alone.

// CHECK-LABEL: func.func @both_l1
// CHECK-NOT: air.dma_memcpy_nd
// CHECK-NOT: vector.transfer_read
// CHECK: linalg.copy ins(%{{.*}} : memref<64xi8, 2>) outs(%{{.*}} : memref<64xi16, 2>)
func.func @both_l1() {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) {
    %a = memref.alloc() : memref<64xi8, 2>
    %b = memref.alloc() : memref<64xi16, 2>
    linalg.copy ins(%a : memref<64xi8, 2>) outs(%b : memref<64xi16, 2>)
    memref.dealloc %a : memref<64xi8, 2>
    memref.dealloc %b : memref<64xi16, 2>
  }
  return
}

// -----

// Conversions without a vector form here, one element at a time as linalg
// converts a scalar: floats of equal width, and index.

// CHECK-LABEL: func.func @scalar_only
// CHECK: scf.for
// CHECK:   memref.load %{{.*}} : memref<32xbf16, 2>
// CHECK-NOT: arith.truncf
// CHECK:   memref.store %{{.*}} : memref<32xf16, 2>
// CHECK: scf.for
// CHECK:   %[[X:.*]] = memref.load %{{.*}} : memref<32xindex, 2>
// CHECK:   arith.index_cast %[[X]] : index to i32
// CHECK-NOT: vector.transfer_read
func.func @scalar_only(%arg0: memref<32xbf16>, %arg1: memref<32xindex>) {
  %c1 = arith.constant 1 : index
  air.herd @h tile (%x, %y) in (%sx=%c1, %sy=%c1) args(%a=%arg0, %b=%arg1) : memref<32xbf16>, memref<32xindex> {
    %l1 = memref.alloc() : memref<32xf16, 2>
    linalg.copy ins(%a : memref<32xbf16>) outs(%l1 : memref<32xf16, 2>)
    %l2 = memref.alloc() : memref<32xi32, 2>
    linalg.copy ins(%b : memref<32xindex>) outs(%l2 : memref<32xi32, 2>)
    memref.dealloc %l1 : memref<32xf16, 2>
    memref.dealloc %l2 : memref<32xi32, 2>
  }
  return
}

