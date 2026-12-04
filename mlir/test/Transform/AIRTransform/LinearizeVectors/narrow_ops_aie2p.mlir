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

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %0 = transform.air.linearize_vectors %f arch = "aie2p" f32_lanes = 32 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
