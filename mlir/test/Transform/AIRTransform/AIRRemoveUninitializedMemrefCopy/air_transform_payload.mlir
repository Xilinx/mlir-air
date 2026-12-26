//===- air_transform_payload.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-transform='filename=%S/air_transform.mlir' %s | FileCheck %s

// Test basic uninitialized memref copy removal
// CHECK-LABEL: @test_basic_uninitialized_copy
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_12]]
// CHECK: linalg.fill ins(%{{.*}} : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_basic_uninitialized_copy() {
  %c0_i32 = arith.constant 0 : i32
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  %subview_11 = memref.subview %alloc_6[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>
  %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
  memref.copy %subview_11, %alloc_12 : memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1> to memref<1x16x8xi32, 2>
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  return
}

// -----

// Test that copy from single-fill source is replaced with fill
// CHECK-LABEL: @test_copy_replaced_with_fill
// CHECK: %[[ALLOC_6:.*]] = memref.alloc() : memref<2x16x8xi32, 1>
// CHECK: linalg.fill ins(%[[C0:.*]] : i32) outs(%[[ALLOC_6]] : memref<2x16x8xi32, 1>)
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: memref.copy
// CHECK: linalg.fill ins(%[[C0]] : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_copy_replaced_with_fill() {
  %c0_i32 = arith.constant 0 : i32
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_6 : memref<2x16x8xi32, 1>)
  %subview_11 = memref.subview %alloc_6[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>
  %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
  memref.copy %subview_11, %alloc_12 : memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1> to memref<1x16x8xi32, 2>
  return
}

// -----

// Test copy with write between alloc and copy (should NOT be removed)
// CHECK-LABEL: @test_copy_with_intermediate_write
// CHECK: %[[ALLOC_6:.*]] = memref.alloc() : memref<2x16x8xi32, 1>
// CHECK: memref.store %{{.*}}, %[[ALLOC_6]]
// CHECK: %[[SUBVIEW_11:.*]] = memref.subview %[[ALLOC_6]][0, 0, 0] [1, 16, 8] [1, 1, 1]
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK: memref.copy %[[SUBVIEW_11]], %[[ALLOC_12]]
func.func @test_copy_with_intermediate_write() {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  memref.store %c0_i32, %alloc_6[%c0, %c0, %c0] : memref<2x16x8xi32, 1>
  %subview_11 = memref.subview %alloc_6[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>
  %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
  memref.copy %subview_11, %alloc_12 : memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1> to memref<1x16x8xi32, 2>
  return
}

// -----

// Test nested scf.forall with uninitialized copy
// CHECK-LABEL: @test_nested_scf_forall
// CHECK: scf.forall (%[[ARG3:.*]]) in (2) {
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_12]]
// CHECK: linalg.fill ins(%{{.*}} : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_nested_scf_forall() {
  %c0_i32 = arith.constant 0 : i32
  scf.forall (%arg3) in (2) {
    %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
    %subview_11 = memref.subview %alloc_6[%arg3, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: ?>, 1>
    %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
    memref.copy %subview_11, %alloc_12 : memref<1x16x8xi32, strided<[128, 8, 1], offset: ?>, 1> to memref<1x16x8xi32, 2>
    linalg.fill ins(%c0_i32 : i32) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  }
  return
}

// -----

// Test copy from function argument (should NOT be removed)
// CHECK-LABEL: @test_copy_from_function_arg
// CHECK: memref.copy %[[ARG0:.*]], %[[ALLOC:.*]]
func.func @test_copy_from_function_arg(%arg0: memref<16x8xi32>) {
  %alloc = memref.alloc() : memref<16x8xi32, 2>
  memref.copy %arg0, %alloc : memref<16x8xi32> to memref<16x8xi32, 2>
  return
}

// -----

// Test complex pattern from the original example
// CHECK-LABEL: @test_complex_pattern
// CHECK: scf.forall (%[[ARG3:.*]]) in (2) {
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_12]]
// CHECK: linalg.fill ins(%{{.*}} : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_complex_pattern() {
  %c0_i32 = arith.constant 0 : i32
  %alloc_2 = memref.alloc() : memref<2x16x128x128xi32, 1>
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  scf.forall (%arg3) in (2) {
    %subview_10 = memref.subview %alloc_2[%arg3, 0, 0, 0] [1, 16, 128, 128] [1, 1, 1, 1] : memref<2x16x128x128xi32, 1> to memref<1x16x128x128xi32, strided<[262144, 16384, 128, 1], offset: ?>, 1>
    %subview_11 = memref.subview %alloc_6[%arg3, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: ?>, 1>
    %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
    memref.copy %subview_11, %alloc_12 : memref<1x16x8xi32, strided<[128, 8, 1], offset: ?>, 1> to memref<1x16x8xi32, 2>
    linalg.fill ins(%c0_i32 : i32) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  }
  return
}

// -----

// Test multiple levels of subviews
// CHECK-LABEL: @test_multiple_subview_levels
// CHECK-NOT: memref.copy %{{.*}}, %{{.*}}
func.func @test_multiple_subview_levels() {
  %alloc_base = memref.alloc() : memref<4x32x16xi32, 1>
  %subview_1 = memref.subview %alloc_base[0, 0, 0] [2, 16, 8] [1, 1, 1] : memref<4x32x16xi32, 1> to memref<2x16x8xi32, strided<[512, 16, 1]>, 1>
  %subview_2 = memref.subview %subview_1[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, strided<[512, 16, 1]>, 1> to memref<1x16x8xi32, strided<[512, 16, 1]>, 1>
  %alloc_dst = memref.alloc() : memref<1x16x8xi32, 2>
  memref.copy %subview_2, %alloc_dst : memref<1x16x8xi32, strided<[512, 16, 1]>, 1> to memref<1x16x8xi32, 2>
  return
}

// -----

// Test multiple uninitialized copies removal
// CHECK-LABEL: @test_multiple_uninitialized_copies
// CHECK: %[[ALLOC_DST_1:.*]] = memref.alloc() : memref<4x128xi32, 2>
// CHECK: %[[ALLOC_DST_2:.*]] = memref.alloc() : memref<1x4x128x128xi32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_DST_1]]
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_DST_2]]
// CHECK: linalg.generic
func.func @test_multiple_uninitialized_copies() {
  %alloc_1 = memref.alloc() : memref<16x128xi32, 1>
  %alloc_2 = memref.alloc() : memref<2x16x128x128xi32, 1>
  
  %subview_1 = memref.subview %alloc_1[0, 0] [4, 128] [1, 1] : memref<16x128xi32, 1> to memref<4x128xi32, strided<[128, 1]>, 1>
  %subview_2 = memref.subview %alloc_2[0, 0, 0, 0] [1, 4, 128, 128] [1, 1, 1, 1] : memref<2x16x128x128xi32, 1> to memref<1x4x128x128xi32, strided<[262144, 16384, 128, 1]>, 1>
  
  %alloc_dst_1 = memref.alloc() : memref<4x128xi32, 2>
  %alloc_dst_2 = memref.alloc() : memref<1x4x128x128xi32, 2>
  
  memref.copy %subview_1, %alloc_dst_1 : memref<4x128xi32, strided<[128, 1]>, 1> to memref<4x128xi32, 2>
  memref.copy %subview_2, %alloc_dst_2 : memref<1x4x128x128xi32, strided<[262144, 16384, 128, 1]>, 1> to memref<1x4x128x128xi32, 2>
  
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (0, d0, d1, 0)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_dst_1 : memref<4x128xi32, 2>) outs(%alloc_dst_2 : memref<1x4x128x128xi32, 2>) {
  ^bb0(%in: i32, %out: i32):
    linalg.yield %in : i32
  }
  return
}

// -----

// Test basic uninitialized linalg.copy removal
// CHECK-LABEL: @test_basic_uninitialized_linalg_copy
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: linalg.copy ins(%{{.*}} : {{.*}}) outs(%[[ALLOC_12]] : {{.*}})
// CHECK: linalg.fill ins(%{{.*}} : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_basic_uninitialized_linalg_copy() {
  %c0_i32 = arith.constant 0 : i32
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  %subview_11 = memref.subview %alloc_6[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>
  %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
  linalg.copy ins(%subview_11 : memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  return
}

// -----

// Test that linalg.copy from single-fill source is replaced with fill
// CHECK-LABEL: @test_linalg_copy_replaced_with_fill
// CHECK: %[[ALLOC_6:.*]] = memref.alloc() : memref<2x16x8xi32, 1>
// CHECK: linalg.fill ins(%[[C0:.*]] : i32) outs(%[[ALLOC_6]] : memref<2x16x8xi32, 1>)
// CHECK: %[[ALLOC_12:.*]] = memref.alloc() : memref<1x16x8xi32, 2>
// CHECK-NOT: linalg.copy
// CHECK: linalg.fill ins(%[[C0]] : i32) outs(%[[ALLOC_12]] : memref<1x16x8xi32, 2>)
func.func @test_linalg_copy_replaced_with_fill() {
  %c0_i32 = arith.constant 0 : i32
  %alloc_6 = memref.alloc() : memref<2x16x8xi32, 1>
  linalg.fill ins(%c0_i32 : i32) outs(%alloc_6 : memref<2x16x8xi32, 1>)
  %subview_11 = memref.subview %alloc_6[0, 0, 0] [1, 16, 8] [1, 1, 1] : memref<2x16x8xi32, 1> to memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>
  %alloc_12 = memref.alloc() : memref<1x16x8xi32, 2>
  linalg.copy ins(%subview_11 : memref<1x16x8xi32, strided<[128, 8, 1], offset: 0>, 1>) outs(%alloc_12 : memref<1x16x8xi32, 2>)
  return
}

// -----

// Test mixed memref.copy and linalg.copy removal
// CHECK-LABEL: @test_mixed_copy_types
// CHECK: %[[ALLOC_DST_1:.*]] = memref.alloc() : memref<16x8xi32, 2>
// CHECK: %[[ALLOC_DST_2:.*]] = memref.alloc() : memref<16x8xi32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[ALLOC_DST_1]]
// CHECK-NOT: linalg.copy ins(%{{.*}} : {{.*}}) outs(%[[ALLOC_DST_2]] : {{.*}})
// CHECK: linalg.generic
func.func @test_mixed_copy_types() {
  %alloc_1 = memref.alloc() : memref<16x8xi32, 1>
  %alloc_2 = memref.alloc() : memref<16x8xi32, 1>
  %alloc_dst_1 = memref.alloc() : memref<16x8xi32, 2>
  %alloc_dst_2 = memref.alloc() : memref<16x8xi32, 2>
  
  memref.copy %alloc_1, %alloc_dst_1 : memref<16x8xi32, 1> to memref<16x8xi32, 2>
  linalg.copy ins(%alloc_2 : memref<16x8xi32, 1>) outs(%alloc_dst_2 : memref<16x8xi32, 2>)
  
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%alloc_dst_1 : memref<16x8xi32, 2>) outs(%alloc_dst_2 : memref<16x8xi32, 2>) {
  ^bb0(%in: i32, %out: i32):
    linalg.yield %in : i32
  }
  return
}

// -----

// A buffer filled before a loop and written back at the end of each trip (a
// running max): the copy out of it reads the previous trip's value, not the
// fill, so it stays.
// CHECK-LABEL: @test_copy_of_loop_carried_buffer
// CHECK: %[[M:.*]] = memref.alloc() : memref<8xf32, 2>
// CHECK: scf.for
// CHECK: %[[T:.*]] = memref.alloc() : memref<8xf32, 2>
// CHECK-NOT: linalg.fill
// CHECK: memref.copy %[[M]], %[[T]]
// CHECK: memref.copy %[[T]], %[[M]]
func.func @test_copy_of_loop_carried_buffer(%x: memref<8xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %ninf = arith.constant 0xFF800000 : f32
  %m = memref.alloc() : memref<8xf32, 2>
  linalg.fill ins(%ninf : f32) outs(%m : memref<8xf32, 2>)
  scf.for %i = %c0 to %c4 step %c1 {
    %t = memref.alloc() : memref<8xf32, 2>
    memref.copy %m, %t : memref<8xf32, 2> to memref<8xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<8xf32, 2>) outs(%t : memref<8xf32, 2>) {
    ^bb0(%in: f32, %out: f32):
      %0 = arith.maxnumf %in, %out : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %m : memref<8xf32, 2> to memref<8xf32, 2>
  }
  return
}

// -----

// The same with the buffer allocated in the loop: each trip has a buffer of
// its own, so the write after the copy does not reach it, and the copy becomes
// a fill.
// CHECK-LABEL: @test_copy_of_buffer_allocated_in_loop
// CHECK: scf.for
// CHECK: %[[M:.*]] = memref.alloc() : memref<8xf32, 2>
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[M]] : memref<8xf32, 2>)
// CHECK: %[[T:.*]] = memref.alloc() : memref<8xf32, 2>
// CHECK-NOT: memref.copy %[[M]], %[[T]]
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[T]] : memref<8xf32, 2>)
// CHECK: linalg.generic
func.func @test_copy_of_buffer_allocated_in_loop(%x: memref<8xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %ninf = arith.constant 0xFF800000 : f32
  scf.for %i = %c0 to %c4 step %c1 {
    %m = memref.alloc() : memref<8xf32, 2>
    linalg.fill ins(%ninf : f32) outs(%m : memref<8xf32, 2>)
    %t = memref.alloc() : memref<8xf32, 2>
    memref.copy %m, %t : memref<8xf32, 2> to memref<8xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<8xf32, 2>) outs(%t : memref<8xf32, 2>) {
    ^bb0(%in: f32, %out: f32):
      %0 = arith.maxnumf %in, %out : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %m : memref<8xf32, 2> to memref<8xf32, 2>
  }
  return
}

// -----

// The iterations of an scf.forall do not pass values through memory: each
// reads its part of the output before it writes it back, and that read is of
// the buffer as left before the loop, so it still becomes a fill.
// CHECK-LABEL: @test_copy_in_forall_of_part_written_back
// CHECK: scf.forall
// CHECK: %[[T:.*]] = memref.alloc() : memref<64xf32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[T]]
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[T]] : memref<64xf32, 2>)
// CHECK: memref.copy %[[T]], %{{.*}}
func.func @test_copy_in_forall_of_part_written_back(%x: memref<64xf32, 2>) {
  %zero = arith.constant 0.0 : f32
  %out = memref.alloc() : memref<256xf32, 1>
  linalg.fill ins(%zero : f32) outs(%out : memref<256xf32, 1>)
  scf.forall (%i) in (4) {
    %off = affine.apply affine_map<(d0) -> (d0 * 64)>(%i)
    %part = memref.subview %out[%off] [64] [1] : memref<256xf32, 1> to memref<64xf32, strided<[1], offset: ?>, 1>
    %t = memref.alloc() : memref<64xf32, 2>
    memref.copy %part, %t : memref<64xf32, strided<[1], offset: ?>, 1> to memref<64xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<64xf32, 2>) outs(%t : memref<64xf32, 2>) {
    ^bb0(%in: f32, %o: f32):
      %0 = arith.addf %in, %o : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %part : memref<64xf32, 2> to memref<64xf32, strided<[1], offset: ?>, 1>
  }
  return
}

// -----

// Each trip copies a slice of its own out of an output row (offset the
// induction variable, size the step) and writes it back: a later trip never
// reads what an earlier one wrote, so the row is still uninitialized when
// copied, and the copy goes (a softmax's output streamed in chunks).
// CHECK-LABEL: @test_copy_of_slice_per_trip
// CHECK: scf.for
// CHECK: %[[T:.*]] = memref.alloc() : memref<4xf32, 2>
// CHECK-NOT: memref.copy %{{.*}}, %[[T]]
// CHECK: linalg.generic
// CHECK: memref.copy %[[T]], %{{.*}}
func.func @test_copy_of_slice_per_trip(%x: memref<4xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %row = memref.alloc() : memref<16xf32, 1>
  scf.for %i = %c0 to %c16 step %c4 {
    %part = memref.subview %row[%i] [4] [1] : memref<16xf32, 1> to memref<4xf32, strided<[1], offset: ?>, 1>
    %t = memref.alloc() : memref<4xf32, 2>
    memref.copy %part, %t : memref<4xf32, strided<[1], offset: ?>, 1> to memref<4xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<4xf32, 2>) outs(%t : memref<4xf32, 2>) {
    ^bb0(%in: f32, %o: f32):
      %0 = math.exp %in : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %part : memref<4xf32, 2> to memref<4xf32, strided<[1], offset: ?>, 1>
  }
  return
}

// -----

// The slices overlap when they are longer than the step: a trip reads what
// the one before wrote, so the copy stays.
// CHECK-LABEL: @test_copy_of_overlapping_slices
// CHECK: scf.for
// CHECK: %[[T:.*]] = memref.alloc() : memref<8xf32, 2>
// CHECK: memref.copy %{{.*}}, %[[T]]
func.func @test_copy_of_overlapping_slices(%x: memref<8xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %row = memref.alloc() : memref<24xf32, 1>
  scf.for %i = %c0 to %c16 step %c4 {
    %part = memref.subview %row[%i] [8] [1] : memref<24xf32, 1> to memref<8xf32, strided<[1], offset: ?>, 1>
    %t = memref.alloc() : memref<8xf32, 2>
    memref.copy %part, %t : memref<8xf32, strided<[1], offset: ?>, 1> to memref<8xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<8xf32, 2>) outs(%t : memref<8xf32, 2>) {
    ^bb0(%in: f32, %o: f32):
      %0 = arith.addf %in, %o : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %part : memref<8xf32, 2> to memref<8xf32, strided<[1], offset: ?>, 1>
  }
  return
}

// -----

// Every trip copies the same slice: a value carried from one trip to the
// next, so the copy stays.
// CHECK-LABEL: @test_copy_of_same_slice_each_trip
// CHECK: scf.for
// CHECK: %[[T:.*]] = memref.alloc() : memref<4xf32, 2>
// CHECK: memref.copy %{{.*}}, %[[T]]
func.func @test_copy_of_same_slice_each_trip(%x: memref<4xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %row = memref.alloc() : memref<16xf32, 1>
  scf.for %i = %c0 to %c16 step %c4 {
    %part = memref.subview %row[%c4] [4] [1] : memref<16xf32, 1> to memref<4xf32, strided<[1], offset: ?>, 1>
    %t = memref.alloc() : memref<4xf32, 2>
    memref.copy %part, %t : memref<4xf32, strided<[1], offset: ?>, 1> to memref<4xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<4xf32, 2>) outs(%t : memref<4xf32, 2>) {
    ^bb0(%in: f32, %o: f32):
      %0 = arith.maxnumf %in, %o : f32
      linalg.yield %0 : f32
    }
    memref.copy %t, %part : memref<4xf32, 2> to memref<4xf32, strided<[1], offset: ?>, 1>
  }
  return
}

// -----

// A call given the slice may write past it (into later trips' slices), so the
// copy stays.
// CHECK-LABEL: @test_copy_of_slice_passed_to_call
// CHECK: scf.for
// CHECK: %[[T:.*]] = memref.alloc() : memref<4xf32, 2>
// CHECK: memref.copy %{{.*}}, %[[T]]
func.func private @slice_writer(memref<4xf32, strided<[1], offset: ?>, 1>)
func.func @test_copy_of_slice_passed_to_call(%x: memref<4xf32, 2>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0.0 : f32
  %row = memref.alloc() : memref<16xf32, 1>
  linalg.fill ins(%zero : f32) outs(%row : memref<16xf32, 1>)
  scf.for %i = %c0 to %c16 step %c4 {
    %part = memref.subview %row[%i] [4] [1] : memref<16xf32, 1> to memref<4xf32, strided<[1], offset: ?>, 1>
    %t = memref.alloc() : memref<4xf32, 2>
    memref.copy %part, %t : memref<4xf32, strided<[1], offset: ?>, 1> to memref<4xf32, 2>
    linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<4xf32, 2>) outs(%t : memref<4xf32, 2>) {
    ^bb0(%in: f32, %o: f32):
      %0 = arith.addf %in, %o : f32
      linalg.yield %0 : f32
    }
    func.call @slice_writer(%part) : (memref<4xf32, strided<[1], offset: ?>, 1>) -> ()
  }
  return
}

// -----

// In a region of several blocks, a fill of the slice on one path reaches the
// copy without dominating it: the copy stays rather than becoming the fill
// made before the loop.
// CHECK-LABEL: @test_copy_after_conditional_fill_of_slice
// CHECK: scf.for
// CHECK: scf.execute_region
// CHECK: %[[T:.*]] = memref.alloc() : memref<4xf32, 2>
// CHECK: memref.copy %{{.*}}, %[[T]]
func.func @test_copy_after_conditional_fill_of_slice(%x: memref<4xf32, 2>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %row = memref.alloc() : memref<16xf32, 1>
  linalg.fill ins(%zero : f32) outs(%row : memref<16xf32, 1>)
  scf.for %i = %c0 to %c16 step %c4 {
    %part = memref.subview %row[%i] [4] [1] : memref<16xf32, 1> to memref<4xf32, strided<[1], offset: ?>, 1>
    scf.execute_region {
      cf.cond_br %c, ^fill, ^use
    ^fill:
      linalg.fill ins(%one : f32) outs(%part : memref<4xf32, strided<[1], offset: ?>, 1>)
      cf.br ^use
    ^use:
      %t = memref.alloc() : memref<4xf32, 2>
      memref.copy %part, %t : memref<4xf32, strided<[1], offset: ?>, 1> to memref<4xf32, 2>
      linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : memref<4xf32, 2>) outs(%t : memref<4xf32, 2>) {
      ^bb0(%in: f32, %o: f32):
        %0 = arith.addf %in, %o : f32
        linalg.yield %0 : f32
      }
      memref.copy %t, %part : memref<4xf32, 2> to memref<4xf32, strided<[1], offset: ?>, 1>
      scf.yield
    }
  }
  return
}
