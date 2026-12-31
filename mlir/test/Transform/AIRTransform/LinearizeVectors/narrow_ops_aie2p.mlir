//===- narrow_ops_aie2p.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// REQUIRES: aie
// RUN: air-opt -transform-interpreter %s | FileCheck %s

// On AIE2P, an elementwise op on fewer lanes than a register holds runs on
// a whole register (32 lanes for a float op, 512 bits for an integer one):
// its operands go into the first lanes, a splat constant becomes the wider
// splat, and the result is the first lanes of the wide one.

// CHECK-LABEL: @narrow_float
// CHECK-SAME: (%[[A:.*]]: vector<8xf32>, %[[B:.*]]: vector<8xf32>)
// CHECK: %[[WA:.*]] = vector.insert_strided_slice %[[A]], %{{.*}} offsets = [0], strides = [1] : vector<8xf32> into vector<32xf32>
// CHECK: %[[WB:.*]] = vector.insert_strided_slice %[[B]], %{{.*}} offsets = [0], strides = [1] : vector<8xf32> into vector<32xf32>
// CHECK: %[[S:.*]] = arith.addf %[[WA]], %[[WB]] : vector<32xf32>
// CHECK: %[[R:.*]] = vector.shuffle %[[S]], %[[S]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK: %[[WR:.*]] = vector.insert_strided_slice %[[R]]
// CHECK: %[[C:.*]] = arith.constant dense<2.000000e+00> : vector<32xf32>
// CHECK: arith.mulf %[[WR]], %[[C]] : vector<32xf32>
func.func @narrow_float(%a: vector<8xf32>, %b: vector<8xf32>) -> vector<8xf32> {
  %c = arith.constant dense<2.0> : vector<8xf32>
  %0 = arith.addf %a, %b : vector<8xf32>
  %1 = arith.mulf %0, %c : vector<8xf32>
  return %1 : vector<8xf32>
}

// CHECK-LABEL: @narrow_int
// CHECK: arith.addi %{{.*}}, %{{.*}} : vector<32xi16>
// CHECK: vector.shuffle {{.*}} : vector<32xi16>, vector<32xi16>
func.func @narrow_int(%a: vector<16xi16>, %b: vector<16xi16>) -> vector<16xi16> {
  %0 = arith.addi %a, %b : vector<16xi16>
  return %0 : vector<16xi16>
}

// Lanes that do not divide a register, 8-bit elements, index elements, and
// ops of 512 bits or more stay as they are.
// CHECK-LABEL: @not_widened
// CHECK-NOT: insert_strided_slice
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<12xf32>
// CHECK: arith.addi %{{.*}}, %{{.*}} : vector<32xi8>
// CHECK: arith.addf %{{.*}}, %{{.*}} : vector<16xf32>
// CHECK: arith.addi %{{.*}}, %{{.*}} : vector<4xindex>
func.func @not_widened(%a: vector<12xf32>, %b: vector<12xf32>, %c: vector<32xi8>, %d: vector<32xi8>, %e: vector<16xf32>, %f: vector<4xindex>) -> (vector<12xf32>, vector<32xi8>, vector<16xf32>, vector<4xindex>) {
  %0 = arith.addf %a, %b : vector<12xf32>
  %1 = arith.addi %c, %d : vector<32xi8>
  %2 = arith.addf %e, %e : vector<16xf32>
  %3 = arith.addi %f, %f : vector<4xindex>
  return %0, %1, %2, %3 : vector<12xf32>, vector<32xi8>, vector<16xf32>, vector<4xindex>
}

// An extf inserted into a register that holds other values stays above the
// insert.
// CHECK-LABEL: @extf_into_value
// CHECK: %[[E:.*]] = arith.extf %{{.*}} : vector<8xbf16> to vector<8xf32>
// CHECK: vector.insert_strided_slice %[[E]], %{{.*}} : vector<8xf32> into vector<32xf32>
func.func @extf_into_value(%a: vector<8xbf16>, %w: vector<32xf32>) -> vector<32xf32> {
  %x = arith.extf %a : vector<8xbf16> to vector<8xf32>
  %0 = vector.insert_strided_slice %x, %w offsets = [0], strides = [1] : vector<8xf32> into vector<32xf32>
  %1 = arith.mulf %0, %w : vector<32xf32>
  return %1 : vector<32xf32>
}

// The bf16 operands are widened to 32 lanes before their extf, so that the
// multiply takes the extf of whole registers.
// CHECK-LABEL: @mul_of_bf16
// CHECK: %[[X:.*]] = vector.insert_strided_slice %{{.*}} : vector<8xbf16> into vector<32xbf16>
// CHECK: %[[EX:.*]] = arith.extf %[[X]] : vector<32xbf16> to vector<32xf32>
// CHECK: %[[Y:.*]] = vector.insert_strided_slice %{{.*}} : vector<8xbf16> into vector<32xbf16>
// CHECK: %[[EY:.*]] = arith.extf %[[Y]] : vector<32xbf16> to vector<32xf32>
// CHECK: arith.mulf %[[EX]], %[[EY]] : vector<32xf32>
func.func @mul_of_bf16(%a: vector<8xbf16>, %b: vector<8xbf16>) -> vector<8xf32> {
  %x = arith.extf %a : vector<8xbf16> to vector<8xf32>
  %y = arith.extf %b : vector<8xbf16> to vector<8xf32>
  %0 = arith.mulf %x, %y : vector<8xf32>
  return %0 : vector<8xf32>
}

// An extf inserted into a vector that is not poison stays where it is.
// CHECK-LABEL: @insert_into_value
// CHECK: %[[E:.*]] = arith.extf %{{.*}} : vector<8xbf16> to vector<8xf32>
// CHECK: vector.insert_strided_slice %[[E]], %{{.*}} : vector<8xf32> into vector<32xf32>
func.func @insert_into_value(%a: vector<8xbf16>, %d: vector<32xf32>) -> vector<32xf32> {
  %x = arith.extf %a : vector<8xbf16> to vector<8xf32>
  %0 = vector.insert_strided_slice %x, %d offsets = [0], strides = [1] : vector<8xf32> into vector<32xf32>
  return %0 : vector<32xf32>
}

// An f32 division is linearized and split into f32_lanes as the other f32
// ops are.
// CHECK-LABEL: @divf
// CHECK-COUNT-2: arith.divf %{{.*}}, %{{.*}} : vector<32xf32>
// CHECK-NOT: arith.divf
func.func @divf(%a: vector<2x32xf32>, %b: vector<2x32xf32>) -> vector<2x32xf32> {
  %0 = arith.divf %a, %b : vector<2x32xf32>
  return %0 : vector<2x32xf32>
}

// A scalable division is not split.
// CHECK-LABEL: @divf_scalable
// CHECK: arith.divf %{{.*}}, %{{.*}} : vector<[64]xf32>
func.func @divf_scalable(%a: vector<[64]xf32>, %b: vector<[64]xf32>) -> vector<[64]xf32> {
  %0 = arith.divf %a, %b : vector<[64]xf32>
  return %0 : vector<[64]xf32>
}

// A value per row computed from bytes (zero-extended, scaled, compared,
// chosen) and replicated across its row is computed on the replicated bytes:
// AIE2P has no integer op on fewer than 512 bits, nor a register-wide
// rewrite of ops on bytes.
// CHECK-LABEL: @per_row_bytes
// CHECK-NOT: vector<4xi16>
// CHECK: vector.shuffle %{{.*}}, %{{.*}} [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3] : vector<4xi8>, vector<4xi8>
// CHECK-DAG: arith.extsi %{{.*}} : vector<32xi8> to vector<32xi16>
// CHECK-DAG: arith.muli %{{.*}}, %{{.*}} : vector<32xi16>
// CHECK-DAG: arith.cmpi eq, %{{.*}}, %{{.*}} : vector<32xi16>
// CHECK: arith.select %{{.*}}, %{{.*}}, %{{.*}} : vector<32xi1>, vector<32xbf16>
// CHECK: arith.mulf %{{.*}}, %{{.*}} : vector<32xbf16>
func.func @per_row_bytes(%s: vector<4xi8>, %x: vector<32xbf16>) -> vector<32xbf16> {
  %c255 = arith.constant dense<255> : vector<4xi16>
  %c128 = arith.constant dense<128> : vector<4xi16>
  %nan = arith.constant dense<0x7FC0> : vector<4xbf16>
  %e = arith.extsi %s : vector<4xi8> to vector<4xi16>
  %z = arith.andi %e, %c255 : vector<4xi16>
  %m = arith.muli %z, %c128 : vector<4xi16>
  %b = arith.bitcast %m : vector<4xi16> to vector<4xbf16>
  %n = arith.cmpi eq, %z, %c255 : vector<4xi16>
  %v = arith.select %n, %nan, %b : vector<4xi1>, vector<4xbf16>
  %r = vector.shuffle %v, %v [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3] : vector<4xbf16>, vector<4xbf16>
  %y = arith.mulf %x, %r : vector<32xbf16>
  return %y : vector<32xbf16>
}

// The nibbles of bytes widened to 16 bits (each byte replicated over two
// lanes, shifted right by 0 and 4 and masked) are unpacked; another mask of
// the same shift, of the nibble's low 3 bits, takes them from the nibbles.
// CHECK-LABEL: @nibbles_of_bytes
// CHECK-NOT: arith.shrui
// CHECK: vector.bitcast %{{.*}} : vector<32xi8> to vector<64xi4>
// CHECK: arith.extui %{{.*}} : vector<64xi4> to vector<64xi8>
// CHECK: %[[F:.*]] = arith.extsi %{{.*}} : vector<32xi8> to vector<32xi16>
// CHECK: %[[M:.*]] = arith.andi %[[F]], %{{.*}} : vector<32xi16>
// CHECK: return %[[F]], %[[M]]
func.func @nibbles_of_bytes(%b: vector<16xi8>) -> (vector<32xi16>, vector<32xi16>) {
  %c255 = arith.constant dense<255> : vector<32xi16>
  %c15 = arith.constant dense<15> : vector<32xi16>
  %c7 = arith.constant dense<7> : vector<32xi16>
  %sh = arith.constant dense<[0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4]> : vector<32xi16>
  %r = vector.shuffle %b, %b [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15] : vector<16xi8>, vector<16xi8>
  %e = arith.extsi %r : vector<32xi8> to vector<32xi16>
  %z = arith.andi %e, %c255 : vector<32xi16>
  %s = arith.shrui %z, %sh : vector<32xi16>
  %n = arith.andi %s, %c15 : vector<32xi16>
  %m = arith.andi %s, %c7 : vector<32xi16>
  return %n, %m : vector<32xi16>, vector<32xi16>
}

// 64 nibbles of zero-extended bytes, one unpack's worth, are aievec.unpack.
// The other mask of the shift, defined after it, is applied where it was.
// CHECK-LABEL: @nibbles_of_bytes_64
// CHECK-NOT: arith.shrui
// CHECK: %[[U:.*]] = aievec.unpack %{{.*}} : vector<32xi8>, vector<64xi8>
// CHECK: %[[F:.*]] = arith.extsi %[[U]] : vector<64xi8> to vector<64xi16>
// CHECK: %[[C7:.*]] = arith.constant dense<7> : vector<64xi16>
// CHECK: %[[M:.*]] = arith.andi %[[F]], %[[C7]] : vector<64xi16>
// CHECK: return %[[F]], %[[M]]
func.func @nibbles_of_bytes_64(%b: vector<32xi8>) -> (vector<64xi16>, vector<64xi16>) {
  %c15 = arith.constant dense<15> : vector<64xi16>
  %sh = arith.constant dense<[0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4]> : vector<64xi16>
  %r = vector.shuffle %b, %b [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31] : vector<32xi8>, vector<32xi8>
  %e = arith.extui %r : vector<64xi8> to vector<64xi16>
  %s = arith.shrui %e, %sh : vector<64xi16>
  %n = arith.andi %s, %c15 : vector<64xi16>
  %c7 = arith.constant dense<7> : vector<64xi16>
  %m = arith.andi %s, %c7 : vector<64xi16>
  return %n, %m : vector<64xi16>, vector<64xi16>
}

// A mask wider than a nibble keeps the shift.
// CHECK-LABEL: @nibbles_of_bytes_wider_mask
// CHECK: %[[S:.*]] = arith.shrui
// CHECK: arith.extui %{{.*}} : vector<64xi4> to vector<64xi8>
// CHECK: arith.andi %[[S]], %{{.*}} : vector<32xi16>
func.func @nibbles_of_bytes_wider_mask(%b: vector<16xi8>) -> (vector<32xi16>, vector<32xi16>) {
  %c15 = arith.constant dense<15> : vector<32xi16>
  %c31 = arith.constant dense<31> : vector<32xi16>
  %sh = arith.constant dense<[0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4]> : vector<32xi16>
  %r = vector.shuffle %b, %b [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15] : vector<16xi8>, vector<16xi8>
  %e = arith.extui %r : vector<32xi8> to vector<32xi16>
  %s = arith.shrui %e, %sh : vector<32xi16>
  %n = arith.andi %s, %c15 : vector<32xi16>
  %m = arith.andi %s, %c31 : vector<32xi16>
  return %n, %m : vector<32xi16>, vector<32xi16>
}

// Sign-extended bytes masked to 7 bits are not the bytes: their high nibbles
// lose a bit, so the shifts stay.
// CHECK-LABEL: @nibbles_of_bytes_masked_narrower
// CHECK-NOT: xi4>
// CHECK: arith.shrui
func.func @nibbles_of_bytes_masked_narrower(%b: vector<16xi8>) -> vector<32xi16> {
  %c127 = arith.constant dense<127> : vector<32xi16>
  %c15 = arith.constant dense<15> : vector<32xi16>
  %sh = arith.constant dense<[0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4]> : vector<32xi16>
  %r = vector.shuffle %b, %b [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15] : vector<16xi8>, vector<16xi8>
  %e = arith.extsi %r : vector<32xi8> to vector<32xi16>
  %z = arith.andi %e, %c127 : vector<32xi16>
  %s = arith.shrui %z, %sh : vector<32xi16>
  %n = arith.andi %s, %c15 : vector<32xi16>
  return %n : vector<32xi16>
}

// Bytes extended to 16 bits and shifted by 0, 4, 8 and 12: the shifts reach
// past the bytes, so the fields are those of the extended words.
// CHECK-LABEL: @nibbles_of_widened_words
// CHECK-NOT: arith.shrui
// CHECK: arith.extui %{{.*}} : vector<64xi4> to vector<64xi8>
func.func @nibbles_of_widened_words(%b: vector<8xi8>) -> vector<32xi16> {
  %c15 = arith.constant dense<15> : vector<32xi16>
  %sh = arith.constant dense<[0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12]> : vector<32xi16>
  %e = arith.extui %b : vector<8xi8> to vector<8xi16>
  %r = vector.shuffle %e, %e [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7] : vector<8xi16>, vector<8xi16>
  %s = arith.shrui %r, %sh : vector<32xi16>
  %n = arith.andi %s, %c15 : vector<32xi16>
  return %n : vector<32xi16>
}

// 12-bit words are not whole bytes, which the unpack reads the words as:
// the shifts stay.
// CHECK-LABEL: @nibbles_of_i12_words
// CHECK-NOT: xi4>
// CHECK: arith.shrui
func.func @nibbles_of_i12_words(%b: vector<8xi12>) -> vector<24xi16> {
  %c15 = arith.constant dense<15> : vector<24xi16>
  %sh = arith.constant dense<[0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8, 0, 4, 8]> : vector<24xi16>
  %r = vector.shuffle %b, %b [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7] : vector<8xi12>, vector<8xi12>
  %e = arith.extui %r : vector<24xi12> to vector<24xi16>
  %s = arith.shrui %e, %sh : vector<24xi16>
  %n = arith.andi %s, %c15 : vector<24xi16>
  return %n : vector<24xi16>
}

// A compare of 16 i32 lanes reads 512 bits, a register's worth, though its
// result is narrow: it is not moved below the shuffle replicating it.
// CHECK-LABEL: @wide_operands_not_replicated
// CHECK: arith.cmpi slt, %{{.*}}, %{{.*}} : vector<16xi32>
// CHECK: vector.shuffle
// CHECK-NOT: vector<32xi32>
func.func @wide_operands_not_replicated(%a: vector<16xi32>, %b: vector<16xi32>) -> vector<32xi1> {
  %c = arith.cmpi slt, %a, %b : vector<16xi32>
  %r = vector.shuffle %c, %c [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15] : vector<16xi1>, vector<16xi1>
  return %r : vector<32xi1>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.linearize_vectors %f arch = "aie2p" f32_lanes = 32 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
