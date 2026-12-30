//===- air_herd_to_aie_mem_bank_errors.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -split-input-file -verify-diagnostics -air-to-aie="row-offset=2 col-offset=0 device=npu2 use-lock-race-condition-fix-auto=true"

// aie.mem_bank must be a non-negative i32.

module {
  air.channel @in [1, 1]
  func.func @negative(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<64xi32> {
      air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          // expected-error @+1 {{aie.mem_bank must be a non-negative i32 bank index}}
          %buf = memref.alloc() {aie.mem_bank = -1 : i32} : memref<64xi32, 2>
          air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          memref.dealloc %buf : memref<64xi32, 2>
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @in [1, 1]
  func.func @wide(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<64xi32> {
      air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          // expected-error @+1 {{aie.mem_bank must be a non-negative i32 bank index}}
          %buf = memref.alloc() {aie.mem_bank = 4294967297 : i64} : memref<64xi32, 2>
          air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          memref.dealloc %buf : memref<64xi32, 2>
        }
      }
    }
    return
  }
}

// -----

// Only a core's L1 alloc takes a bank.

module {
  air.channel @in [1, 1]
  func.func @l2(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0) : memref<64xi32> {
      air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      air.segment @seg {
        // expected-error @+1 {{aie.mem_bank applies only to L1 allocations}}
        %buf = memref.alloc() {aie.mem_bank = 1 : i32} : memref<64xi32, 1>
        air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 1>)
        memref.dealloc %buf : memref<64xi32, 1>
      }
    }
    return
  }
}

// -----

// A DMA a core starts at run time gets its buffer at a fixed address, so the
// buffer cannot also be pinned to a bank.

module {
  air.channel @WIn []
  air.channel @IdxIn []
  air.channel @YOut []
  func.func @device_issue_l1(%arg0: memref<4x256xi32>, %arg1: memref<16xi32>, %arg2: memref<8x256xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<4x256xi32>, memref<16xi32>, memref<8x256xi32> attributes {id = 1 : i32} {
      %1 = air.channel.put async  @IdxIn[] (%arg8[] [] []) {id = 1 : i32} : (memref<16xi32>)
      %2 = air.channel.put async  @WIn[] (%arg7[0, 0] [1, 256] [256, 1]) {id = 2 : i32} : (memref<4x256xi32>)
      %3 = air.channel.put async [%2]  @WIn[] (%arg7[1, 0] [1, 256] [256, 1]) {id = 3 : i32} : (memref<4x256xi32>)
      %4 = air.channel.put async [%3]  @WIn[] (%arg7[2, 0] [1, 256] [256, 1]) {id = 4 : i32} : (memref<4x256xi32>)
      %5 = air.channel.put async [%4]  @WIn[] (%arg7[3, 0] [1, 256] [256, 1]) {id = 5 : i32} : (memref<4x256xi32>)
      %6 = air.channel.get async  @YOut[] (%arg9[] [] []) {id = 6 : i32} : (memref<8x256xi32>)
      %7 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %8 = air.herd @fwd async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c256_i64 = arith.constant 256 : i64
          %c16 = arith.constant 16 : index
          %c256 = arith.constant 256 : index
          %c8 = arith.constant 8 : index
          %c0_i32 = arith.constant 0 : i32
          %c1_1 = arith.constant 1 : index
          %c4 = arith.constant 4 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16xi32, 2 : i32>
          }
          %async_token_2, %results_3 = air.execute -> (memref<8x256xi32, 2 : i32>) {
            %alloc = memref.alloc() {aie.mem_bank = 0 : i32} : memref<8x256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 2 : i32>
          }
          %async_token_4, %results_5 = air.execute -> (memref<8x256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<8x256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<8x256xi32, 2 : i32>
          }
          %9 = air.channel.get async [%async_token]  @IdxIn[] (%results[] [] []) {id = 7 : i32} : (memref<16xi32, 2 : i32>)
          %10 = air.wait_all async [%async_token_2, %9]
          %11 = scf.for %arg14 = %c0 to %c4 step %c1_1 iter_args(%arg15 = %10) -> (!air.async.token) {
            %async_token_9, %results_10 = air.execute [%arg15] -> (i32) {
              %20 = memref.load %results[%arg14] : memref<16xi32, 2 : i32>
              air.execute_terminator %20 : i32
            }
            %15 = arith.index_cast %results_10 : i32 to index
            %16 = arith.index_cast %15 : index to i64
            %17 = arith.muli %16, %c256_i64 : i64
            %async_token_11 = air.execute [%arg15] {
              air.channel.issue  @WIn[] offset(%17 : i64) {issue_id = 7 : i64}
            }
            // expected-error @+1 {{the buffer cannot also request a bank}}
            %18 = air.channel.get async [%async_token_11]  @WIn[] (%results_3[0] [256] [1]) {air.device_issue = 7 : i64, id = 8 : i32} : (memref<8x256xi32, 2 : i32>)
            %19 = air.wait_all async [%async_token_9, %18]
            scf.yield %19 : !air.async.token
          }
          %async_token_6 = air.execute [%11] {
            memref.dealloc %results : memref<16xi32, 2 : i32>
          }
          %12 = air.wait_all async [%async_token_4, %11]
          %13 = scf.for %arg14 = %c0 to %c8 step %c1_1 iter_args(%arg15 = %12) -> (!air.async.token) {
            %15 = scf.for %arg16 = %c0 to %c256 step %c16 iter_args(%arg17 = %arg15) -> (!air.async.token) {
              %async_token_9, %results_10 = air.execute [%arg17] -> (vector<16xi32>) {
                %17 = vector.transfer_read %results_3[%arg14, %arg16], %c0_i32 {in_bounds = [true]} : memref<8x256xi32, 2 : i32>, vector<16xi32>
                air.execute_terminator %17 : vector<16xi32>
              }
              %async_token_11 = air.execute [%arg17] {
                vector.transfer_write %results_10, %results_5[%arg14, %arg16] {in_bounds = [true]} : vector<16xi32>, memref<8x256xi32, 2 : i32>
              }
              %16 = air.wait_all async [%async_token_9, %async_token_11]
              scf.yield %16 : !air.async.token
            }
            scf.yield %15 : !air.async.token
          }
          %async_token_7 = air.execute [%13] {
            memref.dealloc %results_3 : memref<8x256xi32, 2 : i32>
          }
          %14 = air.channel.put async [%13]  @YOut[] (%results_5[] [] []) {id = 9 : i32} : (memref<8x256xi32, 2 : i32>)
          %async_token_8 = air.execute [%14] {
            memref.dealloc %results_5 : memref<8x256xi32, 2 : i32>
          }
        }
        air.wait_all [%8]  {air.segment_end}
      }
    }
    return
  }
}
