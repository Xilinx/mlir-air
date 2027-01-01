//===- air_shared_segment_host_chain.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie="row-offset=2 col-offset=0 device=npu2" | FileCheck %s

// Two funcs whose segments share a name and a body with a host chain are one
// device. Each compilation numbered its own host chains (issues 3 and 4; 7 and
// 8) and named its own channels: the second body repeats the first up to
// those, so its issues are renumbered to the first's and write the device's
// chain.

// CHECK: aie.device(npu2) @seg
// CHECK: aie.runtime_sequence @__air_issue_templates()
// CHECK-DAG: {air.host_chain = 3 : i64
// CHECK-DAG: {air.host_chain = 4 : i64
// CHECK-NOT: aie.device
// CHECK-LABEL: func.func @host_chain(
// CHECK: air.channel.issue @KvIn[] {{.*}}issue_id = 3
// CHECK: air.channel.issue @KvOut[] {{.*}}issue_id = 4
// CHECK-LABEL: func.func @host_chain_again(
// CHECK: air.channel.issue @KvIn[] {{.*}}issue_id = 3
// CHECK: air.channel.issue @KvOut[] {{.*}}issue_id = 4
// CHECK: air.channel.get {{.*}}@KvIn[] {{.*}}air.host_chain = 3
// CHECK: air.channel.put {{.*}}@KvOut[] {{.*}}air.host_chain = 4
module {
  air.channel @KvIn []
  air.channel @KvOut []
  air.channel @YOut []
  air.channel @KvInB []
  air.channel @KvOutB []
  air.channel @YOutB []
  func.func @host_chain(%arg0: memref<8x256xi32>, %arg1: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<8x256xi32>, memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvIn[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        air.channel.issue @KvIn[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 3 : i64}
        air.channel.issue @KvOut[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 4 : i64}
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %7) -> (!air.async.token) {
          %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
            %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
          }
          %11 = air.channel.get async [%async_token, %arg12] @KvIn[] (%results[] [] []) {air.host_chain = 3 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOut[] (%results[] [] []) {air.host_chain = 4 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %async_token_4 = air.execute [%12] {
            memref.dealloc %results : memref<8x256xi32, 1 : i32>
          }
          scf.yield %12 : !air.async.token
        }
        %10 = air.herd @fwd async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token, %results = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token] @KvOut[] (%results[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
          %18 = air.channel.put async [%15] @YOut[] (%results[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %async_token_9 = air.execute [%18] {
            memref.dealloc %results : memref<256xi32, 2 : i32>
          }
        }
        air.wait_all [%9, %10] {air.segment_end}
      }
      %5 = air.channel.get async @YOut[] (%arg8[0, 0] [%1, 256] [256, 1]) {id = 6 : i32} : (memref<8x256xi32>)
    }
    return
  }
  func.func @host_chain_again(%arg0: memref<8x256xi32>, %arg1: memref<8x256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<8x256xi32>, memref<8x256xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = arith.index_cast %arg9 : i32 to index
      %2 = air.channel.put async @KvInB[] (%arg7[0, 0] [%1, 256] [256, 1]) {id = 1 : i32} : (memref<8x256xi32>)
      %3 = air.segment @seg async args(%arg10=%arg9) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2_2 = arith.constant 2 : index
        %c0_3 = arith.constant 0 : index
        %7 = air.wait_all async
        %8 = arith.index_cast %arg10 : i32 to index
        air.channel.issue @KvInB[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 7 : i64}
        air.channel.issue @KvOutB[] length(%8) {air.host_chain, air.length_bound = 8 : i64, issue_id = 8 : i64}
        %9 = scf.for %arg11 = %c0_3 to %c2_2 step %c1_1 iter_args(%arg12 = %7) -> (!air.async.token) {
          %async_token, %results = air.execute -> (memref<8x256xi32, 1 : i32>) {
            %alloc = memref.alloc() : memref<8x256xi32, 1 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 1 : i32>
          }
          %11 = air.channel.get async [%async_token, %arg12] @KvInB[] (%results[] [] []) {air.host_chain = 7 : i64, id = 2 : i32} : (memref<8x256xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @KvOutB[] (%results[] [] []) {air.host_chain = 8 : i64, id = 3 : i32} : (memref<8x256xi32, 1 : i32>)
          %async_token_4 = air.execute [%12] {
            memref.dealloc %results : memref<8x256xi32, 1 : i32>
          }
          scf.yield %12 : !air.async.token
        }
        %10 = air.herd @fwd async tile (%arg11, %arg12) in (%arg13=%c1_1, %arg14=%c1_1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token, %results = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %15 = air.channel.get async [%async_token] @KvOutB[] (%results[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
          %18 = air.channel.put async [%15] @YOutB[] (%results[] [] []) {id = 5 : i32} : (memref<256xi32, 2 : i32>)
          %async_token_9 = air.execute [%18] {
            memref.dealloc %results : memref<256xi32, 2 : i32>
          }
        }
        air.wait_all [%9, %10] {air.segment_end}
      }
      %5 = air.channel.get async @YOutB[] (%arg8[0, 0] [%1, 256] [256, 1]) {id = 6 : i32} : (memref<8x256xi32>)
    }
    return
  }
}
