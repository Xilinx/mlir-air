//===- fuse_channels_shared_shim_order.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-fuse-channels -split-input-file | FileCheck %s

// Three passes over one row: each streams the row's head in chunks on its
// own channel, then the row's last 9 elements on another. All are packet flows
// from the host, which air-to-aie may queue on one shim DMA channel; the core
// takes them in program order. Fusing the three chunk loops into one loop
// would send passes 2 and 3 ahead of the 9-element puts between them, so the
// chunk channels are merged by renaming alone and every put stays in place.

// CHECK-LABEL: func.func @packet
// CHECK: air.launch
// CHECK-NOT: scf.for {{.*}} to %c3
// CHECK: scf.for
// CHECK: air.channel.put {{.*}} @channel_0[
// CHECK: air.channel.put {{.*}} @channel_1[
// CHECK: scf.for
// CHECK: air.channel.put {{.*}} @channel_0[
// CHECK: air.channel.put {{.*}} @channel_3[
// CHECK: scf.for
// CHECK: air.channel.put {{.*}} @channel_0[
// CHECK: air.channel.put {{.*}} @channel_5[
// CHECK: air.herd
// CHECK: air.channel.get {{.*}} @channel_0[
// CHECK: air.channel.get {{.*}} @channel_1[
// CHECK: air.channel.get {{.*}} @channel_0[
// CHECK: air.channel.get {{.*}} @channel_3[
// CHECK: air.channel.get {{.*}} @channel_0[
// CHECK: air.channel.get {{.*}} @channel_5[

module {
  air.channel @channel_0 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_1 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_2 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_3 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_4 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_5 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_6 [1, 1]
  func.func @packet(%arg0: memref<*xf32>, %arg1: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3, %arg4) in (%arg5=%c1, %arg6=%c1, %arg7=%c1) args(%arg8=%arg0, %arg9=%arg1) : memref<*xf32>, memref<*xf32> attributes {id = 1 : i32} {
      %c4992 = arith.constant 4992 : index
      %c832 = arith.constant 832 : index
      %c0 = arith.constant 0 : index
      %1 = air.wait_all async 
      %2 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %1) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_0[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 1 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %3 = air.channel.put async  @channel_1[%c0, %c0] (%arg8[4992] [9] [1]) {id = 2 : i32} : (memref<*xf32>)
      %4 = air.wait_all async 
      %5 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %4) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_2[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 3 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %6 = air.channel.put async  @channel_3[%c0, %c0] (%arg8[4992] [9] [1]) {id = 4 : i32} : (memref<*xf32>)
      %7 = air.wait_all async 
      %8 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %7) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_4[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 5 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %9 = air.channel.put async  @channel_5[%c0, %c0] (%arg8[4992] [9] [1]) {id = 6 : i32} : (memref<*xf32>)
      %10 = air.channel.get async  @channel_6[%c0, %c0] (%arg9[0] [16] [1]) {id = 7 : i32} : (memref<*xf32>)
      %11 = air.segment @s async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %12 = air.herd @h async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 3 : i32} {
          %c0_1 = arith.constant 0 : index
          %c832_2 = arith.constant 832 : index
          %c4992_3 = arith.constant 4992 : index
          %13 = ub.poison : f32
          %async_token, %results = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %async_token_4, %results_5 = air.execute -> (memref<832xf32, 2>) {
            %alloc = memref.alloc() : memref<832xf32, 2>
            air.execute_terminator %alloc : memref<832xf32, 2>
          }
          %14 = air.wait_all async [%async_token, %async_token_4] 
          %15 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %14) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_0[%arg10, %arg11] (%results_5[] [] []) {id = 8 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_6, %results_7 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %16 = air.channel.get async [%async_token_6]  @channel_1[%arg10, %arg11] (%results_7[0] [9] [1]) {id = 9 : i32} : (memref<16xf32, 2>)
          %async_token_8, %results_9 = air.execute [%16] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_7[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_10 = air.execute [%async_token_8, %15] {
            vector.transfer_write %results_9, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %17 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %async_token_10) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_2[%arg10, %arg11] (%results_5[] [] []) {id = 10 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_11, %results_12 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %18 = air.channel.get async [%async_token_11]  @channel_3[%arg10, %arg11] (%results_12[0] [9] [1]) {id = 11 : i32} : (memref<16xf32, 2>)
          %async_token_13, %results_14 = air.execute [%18] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_12[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_15 = air.execute [%async_token_13, %17] {
            vector.transfer_write %results_14, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %19 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %async_token_15) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_4[%arg10, %arg11] (%results_5[] [] []) {id = 12 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_16, %results_17 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %20 = air.channel.get async [%async_token_16]  @channel_5[%arg10, %arg11] (%results_17[0] [9] [1]) {id = 13 : i32} : (memref<16xf32, 2>)
          %async_token_18, %results_19 = air.execute [%20] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_17[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_20 = air.execute [%async_token_18, %19] {
            vector.transfer_write %results_19, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %21 = air.channel.put async [%async_token_20]  @channel_6[%arg10, %arg11] (%results[] [] []) {id = 14 : i32} : (memref<16xf32, 2>)
        }
      }
    }
    return
  }
}

// -----

// The same with circuit-switched channels, each on a shim DMA channel of its
// own: the three chunk loops become one loop of three trips on the host.

// CHECK-LABEL: func.func @stream
// CHECK: air.launch
// CHECK: scf.for {{.*}} to %c3
// CHECK: scf.for
// CHECK: air.channel.put {{.*}} @channel_0[
// CHECK-NOT: air.channel.put {{.*}} @channel_2[
// CHECK-NOT: air.channel.put {{.*}} @channel_4[
// CHECK: air.herd

module {
  air.channel @channel_0 [1, 1]
  air.channel @channel_1 [1, 1]
  air.channel @channel_2 [1, 1]
  air.channel @channel_3 [1, 1]
  air.channel @channel_4 [1, 1]
  air.channel @channel_5 [1, 1]
  air.channel @channel_6 [1, 1]
  func.func @stream(%arg0: memref<*xf32>, %arg1: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3, %arg4) in (%arg5=%c1, %arg6=%c1, %arg7=%c1) args(%arg8=%arg0, %arg9=%arg1) : memref<*xf32>, memref<*xf32> attributes {id = 1 : i32} {
      %c4992 = arith.constant 4992 : index
      %c832 = arith.constant 832 : index
      %c0 = arith.constant 0 : index
      %1 = air.wait_all async 
      %2 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %1) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_0[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 1 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %3 = air.channel.put async  @channel_1[%c0, %c0] (%arg8[4992] [9] [1]) {id = 2 : i32} : (memref<*xf32>)
      %4 = air.wait_all async 
      %5 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %4) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_2[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 3 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %6 = air.channel.put async  @channel_3[%c0, %c0] (%arg8[4992] [9] [1]) {id = 4 : i32} : (memref<*xf32>)
      %7 = air.wait_all async 
      %8 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %7) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_4[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 5 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %9 = air.channel.put async  @channel_5[%c0, %c0] (%arg8[4992] [9] [1]) {id = 6 : i32} : (memref<*xf32>)
      %10 = air.channel.get async  @channel_6[%c0, %c0] (%arg9[0] [16] [1]) {id = 7 : i32} : (memref<*xf32>)
      %11 = air.segment @s async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %12 = air.herd @h async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 3 : i32} {
          %c0_1 = arith.constant 0 : index
          %c832_2 = arith.constant 832 : index
          %c4992_3 = arith.constant 4992 : index
          %13 = ub.poison : f32
          %async_token, %results = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %async_token_4, %results_5 = air.execute -> (memref<832xf32, 2>) {
            %alloc = memref.alloc() : memref<832xf32, 2>
            air.execute_terminator %alloc : memref<832xf32, 2>
          }
          %14 = air.wait_all async [%async_token, %async_token_4] 
          %15 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %14) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_0[%arg10, %arg11] (%results_5[] [] []) {id = 8 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_6, %results_7 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %16 = air.channel.get async [%async_token_6]  @channel_1[%arg10, %arg11] (%results_7[0] [9] [1]) {id = 9 : i32} : (memref<16xf32, 2>)
          %async_token_8, %results_9 = air.execute [%16] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_7[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_10 = air.execute [%async_token_8, %15] {
            vector.transfer_write %results_9, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %17 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %async_token_10) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_2[%arg10, %arg11] (%results_5[] [] []) {id = 10 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_11, %results_12 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %18 = air.channel.get async [%async_token_11]  @channel_3[%arg10, %arg11] (%results_12[0] [9] [1]) {id = 11 : i32} : (memref<16xf32, 2>)
          %async_token_13, %results_14 = air.execute [%18] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_12[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_15 = air.execute [%async_token_13, %17] {
            vector.transfer_write %results_14, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %19 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %async_token_15) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_4[%arg10, %arg11] (%results_5[] [] []) {id = 12 : i32} : (memref<832xf32, 2>)
            %async_token_21, %results_22 = air.execute [%22] -> (vector<16xf32>) {
              %23 = vector.transfer_read %results_5[%c0_1], %13 {in_bounds = [true]} : memref<832xf32, 2>, vector<16xf32>
              air.execute_terminator %23 : vector<16xf32>
            }
            %async_token_23 = air.execute [%async_token_21] {
              vector.transfer_write %results_22, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
            }
            scf.yield %async_token_23 : !air.async.token
          }
          %async_token_16, %results_17 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %20 = air.channel.get async [%async_token_16]  @channel_5[%arg10, %arg11] (%results_17[0] [9] [1]) {id = 13 : i32} : (memref<16xf32, 2>)
          %async_token_18, %results_19 = air.execute [%20] -> (vector<16xf32>) {
            %22 = vector.transfer_read %results_17[%c0_1], %13 {in_bounds = [true]} : memref<16xf32, 2>, vector<16xf32>
            air.execute_terminator %22 : vector<16xf32>
          }
          %async_token_20 = air.execute [%async_token_18, %19] {
            vector.transfer_write %results_19, %results[%c0_1] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, 2>
          }
          %21 = air.channel.put async [%async_token_20]  @channel_6[%arg10, %arg11] (%results[] [] []) {id = 14 : i32} : (memref<16xf32, 2>)
        }
      }
    }
    return
  }
}

// -----

// The put crossed may also sit in the loop of the moved channel: here the
// second loop puts channel_1's element ahead of each channel_2 chunk, and
// fusing channel_2 into channel_0's loop would send its chunks ahead of them.
// channel_2 is renamed in place instead.

// CHECK-LABEL: func.func @nested
// CHECK: air.launch
// CHECK-NOT: scf.for {{.*}} to %c2
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}} @channel_0[
// CHECK: scf.for
// CHECK-NEXT: air.channel.put {{.*}} @channel_1[
// CHECK-NEXT: air.channel.put {{.*}} @channel_0[
// CHECK: air.herd
module {
  air.channel @channel_0 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_1 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @channel_2 [1, 1] {channel_type = "npu_dma_packet"}
  func.func @nested(%arg0: memref<*xf32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3, %arg4) in (%arg5=%c1, %arg6=%c1, %arg7=%c1) args(%arg8=%arg0) : memref<*xf32> attributes {id = 1 : i32} {
      %c4992 = arith.constant 4992 : index
      %c832 = arith.constant 832 : index
      %c0 = arith.constant 0 : index
      %1 = air.wait_all async
      %2 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %1) -> (!air.async.token) {
        %12 = air.channel.put async [%arg11]  @channel_0[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 1 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %4 = air.wait_all async
      %5 = scf.for %arg10 = %c0 to %c4992 step %c832 iter_args(%arg11 = %4) -> (!air.async.token) {
        %11 = air.channel.put async [%arg11]  @channel_1[%c0, %c0] (%arg8[4992] [9] [1]) {id = 2 : i32} : (memref<*xf32>)
        %12 = air.channel.put async [%11]  @channel_2[%c0, %c0] (%arg8[%arg10] [832] [1]) {id = 3 : i32} : (memref<*xf32>)
        scf.yield %12 : !air.async.token
      }
      %11 = air.segment @s async  attributes {id = 2 : i32} {
        %c1_0 = arith.constant 1 : index
        %12 = air.herd @h async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 3 : i32} {
          %c0_1 = arith.constant 0 : index
          %c832_2 = arith.constant 832 : index
          %c4992_3 = arith.constant 4992 : index
          %async_token_4, %results_5 = air.execute -> (memref<832xf32, 2>) {
            %alloc = memref.alloc() : memref<832xf32, 2>
            air.execute_terminator %alloc : memref<832xf32, 2>
          }
          %async_token_6, %results_7 = air.execute -> (memref<16xf32, 2>) {
            %alloc = memref.alloc() : memref<16xf32, 2>
            air.execute_terminator %alloc : memref<16xf32, 2>
          }
          %14 = air.wait_all async [%async_token_4, %async_token_6]
          %15 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %14) -> (!air.async.token) {
            %22 = air.channel.get async [%arg15]  @channel_0[%arg10, %arg11] (%results_5[] [] []) {id = 4 : i32} : (memref<832xf32, 2>)
            scf.yield %22 : !air.async.token
          }
          %17 = scf.for %arg14 = %c0_1 to %c4992_3 step %c832_2 iter_args(%arg15 = %15) -> (!air.async.token) {
            %21 = air.channel.get async [%arg15]  @channel_1[%arg10, %arg11] (%results_7[0] [9] [1]) {id = 5 : i32} : (memref<16xf32, 2>)
            %22 = air.channel.get async [%21]  @channel_2[%arg10, %arg11] (%results_5[] [] []) {id = 6 : i32} : (memref<832xf32, 2>)
            scf.yield %22 : !air.async.token
          }
        }
      }
    }
    return
  }
}
