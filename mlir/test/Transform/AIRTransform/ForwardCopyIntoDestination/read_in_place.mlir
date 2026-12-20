//===- read_in_place.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -allow-unregistered-dialect -transform-interpreter -split-input-file %s | FileCheck %s

// A GEMM core's K step, as triton-shared lowers a kernel that loads from its
// own buffers: a channel's DMA fills the A buffer and the weight packet
// buffer, then the kernel's loads copy them into fresh buffers that the
// compute reads. Each load reads its buffer in place: the DMA into the
// packet buffer, before the A tile's reader, writes another buffer, and the
// tensor allocated there is no buffer.

// CHECK-LABEL: func.func @k_step
// CHECK-SAME: (%[[FIFO:.*]]: memref<*xi8>
// CHECK: %[[A:.*]] = memref.alloc() : memref<4608xi8>
// CHECK: %[[P:.*]] = memref.alloc() : memref<5120xi8>
// CHECK: memref.copy %{{.*}}, %[[A]]
// CHECK: %[[AV:.*]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [2, 16, 2, 8, 9]
// CHECK-NOT: memref.copy
// CHECK: %[[AT:.*]] = bufferization.to_tensor %[[AV]] restrict : memref<2x16x2x8x9xi8
// CHECK: memref.copy %{{.*}}, %[[P]]
// CHECK: %[[PV:.*]] = memref.reinterpret_cast %{{.*}} to offset: [0], sizes: [64, 32]
// CHECK-NOT: memref.copy
// CHECK: %[[PT:.*]] = bufferization.to_tensor %[[PV]] restrict : memref<64x32xi16
// CHECK: linalg.generic {{.*}} ins(%[[AT]] :
// CHECK: linalg.generic {{.*}} ins(%[[PT]] :
func.func @k_step(%fifo: memref<*xi8>) -> (tensor<2x16x2x8x9xf32>, tensor<64x32xf32>) {
  %a = memref.alloc() : memref<4608xi8>
  %p = memref.alloc() : memref<5120xi8>
  %fa = memref.reinterpret_cast %fifo to offset: [0], sizes: [4608], strides: [1] : memref<*xi8> to memref<4608xi8>
  memref.copy %fa, %a : memref<4608xi8> to memref<4608xi8>
  %av = memref.reinterpret_cast %a to offset: [0], sizes: [2, 16, 2, 8, 9], strides: [2304, 144, 72, 9, 1] : memref<4608xi8> to memref<2x16x2x8x9xi8, strided<[2304, 144, 72, 9, 1]>>
  %abuf = memref.alloc() : memref<2x16x2x8x9xi8>
  memref.copy %av, %abuf : memref<2x16x2x8x9xi8, strided<[2304, 144, 72, 9, 1]>> to memref<2x16x2x8x9xi8>
  %at = bufferization.to_tensor %abuf restrict writable : memref<2x16x2x8x9xi8> to tensor<2x16x2x8x9xi8>
  %fp = memref.reinterpret_cast %fifo to offset: [8192], sizes: [5120], strides: [1] : memref<*xi8> to memref<5120xi8, strided<[1], offset: 8192>>
  memref.copy %fp, %p : memref<5120xi8, strided<[1], offset: 8192>> to memref<5120xi8>
  %c0 = arith.constant 0 : index
  %pw = memref.view %p[%c0][] : memref<5120xi8> to memref<2560xi16>
  %pv = memref.reinterpret_cast %pw to offset: [0], sizes: [64, 32], strides: [32, 1] : memref<2560xi16> to memref<64x32xi16, strided<[32, 1]>>
  %pbuf = memref.alloc() : memref<64x32xi16>
  memref.copy %pv, %pbuf : memref<64x32xi16, strided<[32, 1]>> to memref<64x32xi16>
  %pt = bufferization.to_tensor %pbuf restrict writable : memref<64x32xi16> to tensor<64x32xi16>
  %e0 = bufferization.alloc_tensor() : tensor<2x16x2x8x9xf32>
  %ad = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%at : tensor<2x16x2x8x9xi8>) outs(%e0 : tensor<2x16x2x8x9xf32>) {
  ^bb0(%in: i8, %out: f32):
    %v = arith.sitofp %in : i8 to f32
    linalg.yield %v : f32
  } -> tensor<2x16x2x8x9xf32>
  %e1 = tensor.empty() : tensor<64x32xf32>
  %pd = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%pt : tensor<64x32xi16>) outs(%e1 : tensor<64x32xf32>) {
  ^bb0(%in: i16, %out: f32):
    %v = arith.sitofp %in : i16 to f32
    linalg.yield %v : f32
  } -> tensor<64x32xf32>
  return %ad, %pd : tensor<2x16x2x8x9xf32>, tensor<64x32xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The next K step's DMA refills the buffer before the loaded tile is read
// (through a slice of it): the load's copy keeps the old data, and stays.

// CHECK-LABEL: func.func @refilled_before_read
// CHECK: %[[A:.*]] = memref.alloc()
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK: memref.copy %[[A]], %[[B]]
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @refilled_before_read(%fifo: memref<4608xi8>) -> tensor<4608xf32> {
  %a = memref.alloc() : memref<4608xi8>
  memref.copy %fifo, %a : memref<4608xi8> to memref<4608xi8>
  %buf = memref.alloc() : memref<4608xi8>
  memref.copy %a, %buf : memref<4608xi8> to memref<4608xi8>
  %t = bufferization.to_tensor %buf restrict writable : memref<4608xi8> to tensor<4608xi8>
  %s = tensor.extract_slice %t[0] [4608] [1] : tensor<4608xi8> to tensor<4608xi8>
  memref.copy %fifo, %a : memref<4608xi8> to memref<4608xi8>
  %e = tensor.empty() : tensor<4608xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%s : tensor<4608xi8>) outs(%e : tensor<4608xf32>) {
  ^bb0(%in: i8, %out: f32):
    %v = arith.sitofp %in : i8 to f32
    linalg.yield %v : f32
  } -> tensor<4608xf32>
  return %d : tensor<4608xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A load from a function argument (memory outside the function, as DDR) is
// how data comes in: its copy stays.

// CHECK-LABEL: func.func @from_argument
// CHECK: memref.copy %{{.*}}, %[[B:.*]] : memref<64xf32> to memref<64xf32>
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @from_argument(%src: memref<64xf32>) -> tensor<64xf32> {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %d : tensor<64xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A load from an argument the function marks `llvm.noalias` (an L1 buffer a
// core is passed, which no other argument overlaps) reads it in place, even
// with a write through another argument before the reader.

// CHECK-LABEL: func.func @from_noalias_argument
// CHECK-NOT: memref.copy
// CHECK: %[[T:.*]] = bufferization.to_tensor %{{.*}} restrict : memref<64xf32
// CHECK: memref.store
// CHECK: linalg.generic {{.*}} ins(%[[T]] :
func.func @from_noalias_argument(%src: memref<64xf32> {llvm.noalias}, %other: memref<64xf32>) -> tensor<64xf32> {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %c0 = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  memref.store %z, %other[%c0] : memref<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %d : tensor<64xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The `llvm.noalias` argument itself is written before the reader: the
// load's copy keeps the old data, and stays.

// CHECK-LABEL: func.func @noalias_argument_written
// CHECK: memref.copy %{{.*}}, %[[B:.*]] : memref<64xf32> to memref<64xf32>
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @noalias_argument_written(%src: memref<64xf32> {llvm.noalias}) -> tensor<64xf32> {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %c0 = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  memref.store %z, %src[%c0] : memref<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %d : tensor<64xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The loaded tile is carried out of the loop trip: read after the trip, when
// the next trip's DMA may have refilled the buffer. The copy stays.

// CHECK-LABEL: func.func @carried_out
// CHECK: %[[A:.*]] = memref.alloc()
// CHECK: scf.for
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK: memref.copy %[[A]], %[[B]]
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @carried_out(%fifo: memref<16xf32>, %n: index) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.alloc() : memref<16xf32>
  %init = tensor.empty() : tensor<16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<16xf32>) {
    memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
    %buf = memref.alloc() : memref<16xf32>
    memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
    %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
    scf.yield %t : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// An op of unknown effects between the load and its reader might write the
// buffer: the copy stays.

// CHECK-LABEL: func.func @unknown_write_between
// CHECK: %[[A:.*]] = memref.alloc()
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK: memref.copy %[[A]], %[[B]]
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @unknown_write_between(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  "test.unknown"(%a) : (memref<16xf32>) -> ()
  %e = tensor.empty() : tensor<16xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<16xf32>) outs(%e : tensor<16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<16xf32>
  return %d : tensor<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Another tensor of (a view of) the source buffer, which a fill writes
// before the load's reader: the buffer changes after the copy, with no memref effect to show
// it. The load keeps its copy.

// CHECK-LABEL: func.func @source_tensor_written
// CHECK: %[[A:.*]] = memref.alloc() : memref<16xf32>
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16xf32>
// CHECK: memref.copy %[[A]], %[[BUF]]
// CHECK: bufferization.to_tensor %[[BUF]] restrict writable
func.func @source_tensor_written(%fifo: memref<16xf32>) -> (tensor<16xf32>, tensor<8xf32>) {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %av = memref.subview %a[0] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1]>>
  %u = bufferization.to_tensor %av restrict writable : memref<8xf32, strided<[1]>> to tensor<8xf32>
  %z = arith.constant 0.0 : f32
  %w = linalg.fill ins(%z : f32) outs(%u : tensor<8xf32>) -> tensor<8xf32>
  %e = tensor.empty() : tensor<16xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<16xf32>) outs(%e : tensor<16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<16xf32>
  return %d, %w : tensor<16xf32>, tensor<8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The other tensor of the source buffer is only read: the buffer cannot
// change after the copy, and the load reads the source in place.

// CHECK-LABEL: func.func @source_tensor_read_only
// CHECK: %[[A:.*]] = memref.alloc() : memref<16xf32>
// CHECK-NOT: memref.copy %[[A]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[A]] restrict :
// CHECK: linalg.generic {{.*}} ins(%[[T]] :
func.func @source_tensor_read_only(%fifo: memref<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %u = bufferization.to_tensor %a restrict : memref<16xf32> to tensor<16xf32>
  %e = tensor.empty() : tensor<16xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<16xf32>) outs(%e : tensor<16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<16xf32>
  return %d, %u : tensor<16xf32>, tensor<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A load the tensor of which is not `restrict`, is read in another block,
// inside an asynchronous op, or through an alias the refill comes before,
// keeps its copy; so does one with an op of unknown effects between, and
// one whose source is a hierarchy's argument rather than a buffer the
// function allocates.

// CHECK-LABEL: func.func @not_restrict
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-NEXT: bufferization.to_tensor %[[B]] :
// CHECK-LABEL: func.func @read_in_successor
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-NEXT: bufferization.to_tensor %[[B]] restrict
// CHECK-LABEL: func.func @read_in_execute
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-LABEL: func.func @refilled_before_reshape_read
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-LABEL: func.func @unknown_alias
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-LABEL: func.func @unknown_op_between
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-LABEL: func.func @herd_argument
// CHECK: air.herd
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :

func.func @not_restrict(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf : memref<16xf32> to tensor<16xf32>
  %n = tensor.empty() : tensor<16xf32>
  %u = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
  return %u : tensor<16xf32>
}
func.func @read_in_successor(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  cf.br ^bb1
^bb1:
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %n = tensor.empty() : tensor<16xf32>
  %u = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
  return %u : tensor<16xf32>
}

func.func @read_in_execute(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %tok, %u = air.execute -> (tensor<16xf32>) {
    %n = tensor.empty() : tensor<16xf32>
    %c = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
    air.execute_terminator %c : tensor<16xf32>
  }
  return %u : tensor<16xf32>
}
func.func @refilled_before_reshape_read(%fifo: memref<16xf32>) -> tensor<4x4xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %shape = arith.constant dense<[4, 4]> : tensor<2xindex>
  %r = tensor.reshape %t(%shape) : (tensor<16xf32>, tensor<2xindex>) -> tensor<4x4xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %n = tensor.empty() : tensor<4x4xf32>
  %u = linalg.copy ins(%r : tensor<4x4xf32>) outs(%n : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %u : tensor<4x4xf32>
}
func.func @unknown_alias(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %r = builtin.unrealized_conversion_cast %t : tensor<16xf32> to tensor<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %n = tensor.empty() : tensor<16xf32>
  %u = linalg.copy ins(%r : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
  return %u : tensor<16xf32>
}
func.func @unknown_op_between(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  "test.unknown"() : () -> ()
  %n = tensor.empty() : tensor<16xf32>
  %u = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
  return %u : tensor<16xf32>
}
func.func @herd_argument(%fifo: memref<16xf32>) {
  %c1 = arith.constant 1 : index
  %a = memref.alloc() : memref<16xf32>
  air.herd tile (%x, %y) in (%sx = %c1, %sy = %c1) args(%h = %a, %f = %fifo) : memref<16xf32>, memref<16xf32> {
    memref.copy %f, %h : memref<16xf32> to memref<16xf32>
    %buf = memref.alloc() : memref<16xf32, 2>
    memref.copy %h, %buf : memref<16xf32> to memref<16xf32, 2>
    %t = bufferization.to_tensor %buf restrict writable : memref<16xf32, 2> to tensor<16xf32>
    %n = tensor.empty() : tensor<16xf32>
    %u = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
    bufferization.materialize_in_destination %u in writable %f : (tensor<16xf32>, memref<16xf32>) -> ()
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Without `read_in_place`, the load keeps its copy.

// CHECK-LABEL: func.func @not_asked
// CHECK: memref.copy
// CHECK-NEXT: %[[B:.*]] = memref.alloc()
// CHECK-NEXT: memref.copy %{{.*}}, %[[B]] :
// CHECK-NEXT: bufferization.to_tensor %[[B]] restrict
func.func @not_asked(%fifo: memref<16xf32>) -> tensor<16xf32> {
  %a = memref.alloc() : memref<16xf32>
  memref.copy %fifo, %a : memref<16xf32> to memref<16xf32>
  %buf = memref.alloc() : memref<16xf32>
  memref.copy %a, %buf : memref<16xf32> to memref<16xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<16xf32> to tensor<16xf32>
  %n = tensor.empty() : tensor<16xf32>
  %u = linalg.copy ins(%t : tensor<16xf32>) outs(%n : tensor<16xf32>) -> tensor<16xf32>
  return %u : tensor<16xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A load of an accumulator's block, a matmul into it and a store back: the
// block is updated in place. Another load of the buffer, whose store goes
// elsewhere, keeps its copy (the buffer is read before the first block's
// store).

// CHECK-LABEL: func.func @update_in_place
// CHECK: %[[ACC:.*]] = memref.alloc() : memref<64xf32>
// CHECK: %[[V:.*]] = memref.reinterpret_cast %[[ACC]]
// CHECK-NOT: memref.copy
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[V]] restrict writable
// CHECK: linalg.matmul {{.*}} outs(%[[T]] :
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable %[[V]]
func.func @update_in_place(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) {
  %acc = memref.alloc() : memref<64xf32>
  %v = memref.reinterpret_cast %acc to offset: [0], sizes: [8, 8], strides: [8, 1] : memref<64xf32> to memref<8x8xf32, strided<[8, 1]>>
  %buf = memref.alloc() : memref<8x8xf32>
  memref.copy %v, %buf : memref<8x8xf32, strided<[8, 1]>> to memref<8x8xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<8x8xf32> to tensor<8x8xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%t : tensor<8x8xf32>) -> tensor<8x8xf32>
  bufferization.materialize_in_destination %r in writable %v : (tensor<8x8xf32>, memref<8x8xf32, strided<[8, 1]>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The buffer is read between the load and the store back: updated in place,
// the read would see the matmul's result. The copy stays.

// CHECK-LABEL: func.func @read_before_store_back
// CHECK: memref.copy
// CHECK: bufferization.to_tensor %{{.*}} restrict writable : memref<8x8xf32> to
func.func @read_before_store_back(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> f32 {
  %acc = memref.alloc() : memref<64xf32>
  %v = memref.reinterpret_cast %acc to offset: [0], sizes: [8, 8], strides: [8, 1] : memref<64xf32> to memref<8x8xf32, strided<[8, 1]>>
  %buf = memref.alloc() : memref<8x8xf32>
  memref.copy %v, %buf : memref<8x8xf32, strided<[8, 1]>> to memref<8x8xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<8x8xf32> to tensor<8x8xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%t : tensor<8x8xf32>) -> tensor<8x8xf32>
  %c0 = arith.constant 0 : index
  %x = memref.load %acc[%c0] : memref<64xf32>
  bufferization.materialize_in_destination %r in writable %v : (tensor<8x8xf32>, memref<8x8xf32, strided<[8, 1]>>) -> ()
  return %x : f32
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// A block read in place (no copy) that a matmul updates and that is stored
// back: the read becomes writable, so that the matmul updates the block where
// it is.

// CHECK-LABEL: func.func @read_in_place_updated
// CHECK: %[[V:.*]] = memref.reinterpret_cast
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[V]] restrict writable
// CHECK: linalg.matmul {{.*}} outs(%[[T]] :
func.func @read_in_place_updated(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) {
  %acc = memref.alloc() : memref<64xf32>
  %v = memref.reinterpret_cast %acc to offset: [0], sizes: [8, 8], strides: [8, 1] : memref<64xf32> to memref<8x8xf32, strided<[8, 1]>>
  %t = bufferization.to_tensor %v restrict : memref<8x8xf32, strided<[8, 1]>> to tensor<8x8xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%t : tensor<8x8xf32>) -> tensor<8x8xf32>
  bufferization.materialize_in_destination %r in writable %v : (tensor<8x8xf32>, memref<8x8xf32, strided<[8, 1]>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The store back goes through a memref.cast of the read's memref (to a
// dynamic offset): the same memory, updated in place.

// CHECK-LABEL: func.func @stored_back_through_cast
// CHECK: bufferization.to_tensor %{{.*}} restrict writable
func.func @stored_back_through_cast(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) {
  %acc = memref.alloc() : memref<128xf32>
  %v = memref.reinterpret_cast %acc to offset: [64], sizes: [8, 8], strides: [8, 1] : memref<128xf32> to memref<8x8xf32, strided<[8, 1], offset: 64>>
  %c = memref.cast %v : memref<8x8xf32, strided<[8, 1], offset: 64>> to memref<8x8xf32, strided<[8, 1], offset: ?>>
  %t = bufferization.to_tensor %v restrict : memref<8x8xf32, strided<[8, 1], offset: 64>> to tensor<8x8xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%t : tensor<8x8xf32>) -> tensor<8x8xf32>
  bufferization.materialize_in_destination %r in writable %c : (tensor<8x8xf32>, memref<8x8xf32, strided<[8, 1], offset: ?>>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// With `arguments`, the same load reads the argument in place.

// CHECK-LABEL: func.func @from_argument_in_place
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: %[[T:.*]] = bufferization.to_tensor %{{.*}} restrict : memref<64xf32> to tensor<64xf32>
// CHECK: linalg.generic {{.*}} ins(%[[T]] :
func.func @from_argument_in_place(%src: memref<64xf32>) -> tensor<64xf32> {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  return %d : tensor<64xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place arguments : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The result is computed in a writable tensor of another argument, which
// tensor ops write without a memref effect. Without `llvm.noalias` the two
// arguments may alias, so the input keeps its copy.

// CHECK-LABEL: func.func @argument_may_alias_written
// CHECK: memref.copy %{{.*}}, %[[B:.*]] : memref<64xf32> to memref<64xf32>
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @argument_may_alias_written(%src: memref<64xf32>, %dst: memref<64xf32>) {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %o = bufferization.to_tensor %dst restrict writable : memref<64xf32> to tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%o : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %d in restrict writable %dst : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place arguments : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The same with the output marked `llvm.noalias`: the input is read in
// place.

// CHECK-LABEL: func.func @argument_noalias_written
// CHECK-NOT: memref.copy
// CHECK: bufferization.to_tensor %{{.*}} restrict : memref<64xf32> to tensor<64xf32>
func.func @argument_noalias_written(%src: memref<64xf32>, %dst: memref<64xf32> {llvm.noalias}) {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  %o = bufferization.to_tensor %dst restrict writable : memref<64xf32> to tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%o : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = arith.negf %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %d in restrict writable %dst : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place arguments : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// The argument is written between the copy and the last read of the tensor,
// so the copy stays, even with `arguments`.

// CHECK-LABEL: func.func @argument_written_between
// CHECK: memref.copy %{{.*}}, %[[B:.*]] : memref<64xf32> to memref<64xf32>
// CHECK: bufferization.to_tensor %[[B]] restrict writable
func.func @argument_written_between(%src: memref<64xf32>, %v: f32, %i: index) -> tensor<64xf32> {
  %buf = memref.alloc() : memref<64xf32>
  memref.copy %src, %buf : memref<64xf32> to memref<64xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<64xf32> to tensor<64xf32>
  memref.store %v, %src[%i] : memref<64xf32>
  %e = tensor.empty() : tensor<64xf32>
  %d = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%t : tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %n = arith.negf %in : f32
    linalg.yield %n : f32
  } -> tensor<64xf32>
  return %d : tensor<64xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place arguments : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// Another writable tensor of the block (not `restrict`: it may alias the
// read's buffer) is made before the copy, and tensor ops (with no memref
// effect) write it after the copy, before the store back: updated in place,
// the block would take those writes. The copy stays.

// CHECK-LABEL: func.func @writable_tensor_between
// CHECK: memref.copy
// CHECK: bufferization.to_tensor %{{.*}} restrict writable : memref<8x8xf32> to
func.func @writable_tensor_between(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %acc = memref.alloc() : memref<64xf32>
  %v = memref.reinterpret_cast %acc to offset: [0], sizes: [8, 8], strides: [8, 1] : memref<64xf32> to memref<8x8xf32, strided<[8, 1]>>
  %o = bufferization.to_tensor %v writable : memref<8x8xf32, strided<[8, 1]>> to tensor<8x8xf32>
  %buf = memref.alloc() : memref<8x8xf32>
  memref.copy %v, %buf : memref<8x8xf32, strided<[8, 1]>> to memref<8x8xf32>
  %t = bufferization.to_tensor %buf restrict writable : memref<8x8xf32> to tensor<8x8xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%t : tensor<8x8xf32>) -> tensor<8x8xf32>
  %z = arith.constant 0.0 : f32
  %o2 = linalg.fill ins(%z : f32) outs(%o : tensor<8x8xf32>) -> tensor<8x8xf32>
  bufferization.materialize_in_destination %r in writable %v : (tensor<8x8xf32>, memref<8x8xf32, strided<[8, 1]>>) -> ()
  return %o2 : tensor<8x8xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %r = transform.air.forward_copy_into_destination %f read_in_place : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
