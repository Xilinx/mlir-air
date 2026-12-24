// RUN: air-opt %s -air-to-aie-direct='device=npu2 emit-while-loop=false' | FileCheck %s

// Several launches outside ELF output: a device per launch, its sequence
// named after it, and a default device whose sequence runs them in turn.

// CHECK: aie.device(npu2) @segment0000
// CHECK: aie.runtime_sequence @segment0000_sequence(
// CHECK: aie.device(npu2) @segment0001
// CHECK: aie.device(npu2) {
// CHECK-NEXT: aie.runtime_sequence @copy(
// CHECK-NEXT: aiex.configure @segment0000 {
// CHECK-NEXT: aiex.run @segment0000_sequence(
// CHECK: aiex.configure @segment0001 {

module {
  air.channel @ChanIn0000 []
  air.channel @ChanOut0000 []
  air.channel @ChanIn0001 []
  air.channel @ChanOut0001 []
  air.channel @ChanIn0100 []
  air.channel @ChanOut0100 []
  air.channel @ChanIn0101 []
  air.channel @ChanOut0101 []
  func.func @copy(%arg0: memref<32x16xi32>, %arg1: memref<32x16xi32>) {
    %0 = air.launch @launch0000 async () in () args(%arg2=%arg0, %arg3=%arg1) : memref<32x16xi32>, memref<32x16xi32> attributes {id = 1 : i32} {
      %4 = air.channel.put async  @ChanIn0000[] (%arg2[0, 0] [16, 8] [16, 1]) {id = 1 : i32} : (memref<32x16xi32>)
      %5 = air.segment @segment0000 async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1 = arith.constant 1 : index
        %7 = air.herd @xaddherd0000 async  tile (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c8 = arith.constant 8 : index
          %c1_0 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %async_token_1, %results_2 = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %8 = air.channel.get async [%async_token]  @ChanIn0000[] (%results[] [] []) {id = 2 : i32} : (memref<16x8xi32, 2 : i32>)
          %9 = air.wait_all async [%async_token_1, %8] 
          %10 = scf.for %arg8 = %c0 to %c16 step %c1_0 iter_args(%arg9 = %9) -> (!air.async.token) {
            %12 = scf.for %arg10 = %c0 to %c8 step %c1_0 iter_args(%arg11 = %arg9) -> (!air.async.token) {
              %async_token_5, %results_6 = air.execute [%arg11] -> (i32) {
                %13 = memref.load %results[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
                air.execute_terminator %13 : i32
              }
              %async_token_7 = air.execute [%async_token_5] {
                memref.store %results_6, %results_2[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
              }
              scf.yield %async_token_7 : !air.async.token
            }
            scf.yield %12 : !air.async.token
          }
          %11 = air.channel.put async [%10]  @ChanOut0000[] (%results_2[] [] []) {id = 3 : i32} : (memref<16x8xi32, 2 : i32>)
          %async_token_3 = air.execute [%10] {
            memref.dealloc %results : memref<16x8xi32, 2 : i32>
          }
          %async_token_4 = air.execute [%11] {
            memref.dealloc %results_2 : memref<16x8xi32, 2 : i32>
          }
        }
        air.wait_all [%7]  {air.segment_end}
      }
      %6 = air.channel.get async  @ChanOut0000[] (%arg3[0, 0] [16, 8] [16, 1]) {id = 4 : i32} : (memref<32x16xi32>)
    }
    %1 = air.launch @launch0001 async [%0] () in () args(%arg2=%arg0, %arg3=%arg1) : memref<32x16xi32>, memref<32x16xi32> attributes {id = 4 : i32} {
      %4 = air.channel.put async  @ChanIn0001[] (%arg2[0, 8] [16, 8] [16, 1]) {id = 5 : i32} : (memref<32x16xi32>)
      %5 = air.segment @segment0001 async  attributes {id = 5 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1 = arith.constant 1 : index
        %7 = air.herd @xaddherd0001 async  tile (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) attributes {id = 6 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c1_i32 = arith.constant 1 : i32
          %c8 = arith.constant 8 : index
          %c1_0 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %async_token_1, %results_2 = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %8 = air.channel.get async [%async_token]  @ChanIn0001[] (%results[] [] []) {id = 6 : i32} : (memref<16x8xi32, 2 : i32>)
          %9 = air.wait_all async [%async_token_1, %8] 
          %10 = scf.for %arg8 = %c0 to %c16 step %c1_0 iter_args(%arg9 = %9) -> (!air.async.token) {
            %12 = scf.for %arg10 = %c0 to %c8 step %c1_0 iter_args(%arg11 = %arg9) -> (!air.async.token) {
              %async_token_5, %results_6 = air.execute [%arg11] -> (i32) {
                %14 = memref.load %results[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
                air.execute_terminator %14 : i32
              }
              air.wait_all [%async_token_5] 
              %13 = arith.addi %results_6, %c1_i32 : i32
              %async_token_7 = air.execute [%async_token_5] {
                memref.store %13, %results_2[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
              }
              scf.yield %async_token_7 : !air.async.token
            }
            scf.yield %12 : !air.async.token
          }
          %11 = air.channel.put async [%10]  @ChanOut0001[] (%results_2[] [] []) {id = 7 : i32} : (memref<16x8xi32, 2 : i32>)
          %async_token_3 = air.execute [%10] {
            memref.dealloc %results : memref<16x8xi32, 2 : i32>
          }
          %async_token_4 = air.execute [%11] {
            memref.dealloc %results_2 : memref<16x8xi32, 2 : i32>
          }
        }
        air.wait_all [%7]  {air.segment_end}
      }
      %6 = air.channel.get async  @ChanOut0001[] (%arg3[0, 8] [16, 8] [16, 1]) {id = 8 : i32} : (memref<32x16xi32>)
    }
    %2 = air.launch @launch0100 async [%1] () in () args(%arg2=%arg0, %arg3=%arg1) : memref<32x16xi32>, memref<32x16xi32> attributes {id = 7 : i32} {
      %4 = air.channel.put async  @ChanIn0100[] (%arg2[16, 0] [16, 8] [16, 1]) {id = 9 : i32} : (memref<32x16xi32>)
      %5 = air.segment @segment0100 async  attributes {id = 8 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1 = arith.constant 1 : index
        %7 = air.herd @xaddherd0100 async  tile (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) attributes {id = 9 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c2_i32 = arith.constant 2 : i32
          %c8 = arith.constant 8 : index
          %c1_0 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %async_token_1, %results_2 = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %8 = air.channel.get async [%async_token]  @ChanIn0100[] (%results[] [] []) {id = 10 : i32} : (memref<16x8xi32, 2 : i32>)
          %9 = air.wait_all async [%async_token_1, %8] 
          %10 = scf.for %arg8 = %c0 to %c16 step %c1_0 iter_args(%arg9 = %9) -> (!air.async.token) {
            %12 = scf.for %arg10 = %c0 to %c8 step %c1_0 iter_args(%arg11 = %arg9) -> (!air.async.token) {
              %async_token_5, %results_6 = air.execute [%arg11] -> (i32) {
                %14 = memref.load %results[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
                air.execute_terminator %14 : i32
              }
              air.wait_all [%async_token_5] 
              %13 = arith.addi %results_6, %c2_i32 : i32
              %async_token_7 = air.execute [%async_token_5] {
                memref.store %13, %results_2[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
              }
              scf.yield %async_token_7 : !air.async.token
            }
            scf.yield %12 : !air.async.token
          }
          %11 = air.channel.put async [%10]  @ChanOut0100[] (%results_2[] [] []) {id = 11 : i32} : (memref<16x8xi32, 2 : i32>)
          %async_token_3 = air.execute [%10] {
            memref.dealloc %results : memref<16x8xi32, 2 : i32>
          }
          %async_token_4 = air.execute [%11] {
            memref.dealloc %results_2 : memref<16x8xi32, 2 : i32>
          }
        }
        air.wait_all [%7]  {air.segment_end}
      }
      %6 = air.channel.get async  @ChanOut0100[] (%arg3[16, 0] [16, 8] [16, 1]) {id = 12 : i32} : (memref<32x16xi32>)
    }
    %3 = air.launch @launch0101 async [%2] () in () args(%arg2=%arg0, %arg3=%arg1) : memref<32x16xi32>, memref<32x16xi32> attributes {id = 10 : i32} {
      %4 = air.channel.put async  @ChanIn0101[] (%arg2[16, 8] [16, 8] [16, 1]) {id = 13 : i32} : (memref<32x16xi32>)
      %5 = air.segment @segment0101 async  attributes {id = 11 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1 = arith.constant 1 : index
        %7 = air.herd @xaddherd0101 async  tile (%arg4, %arg5) in (%arg6=%c1, %arg7=%c1) attributes {id = 12 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c3_i32 = arith.constant 3 : i32
          %c8 = arith.constant 8 : index
          %c1_0 = arith.constant 1 : index
          %c16 = arith.constant 16 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %async_token_1, %results_2 = air.execute -> (memref<16x8xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16x8xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16x8xi32, 2 : i32>
          }
          %8 = air.channel.get async [%async_token]  @ChanIn0101[] (%results[] [] []) {id = 14 : i32} : (memref<16x8xi32, 2 : i32>)
          %9 = air.wait_all async [%async_token_1, %8] 
          %10 = scf.for %arg8 = %c0 to %c16 step %c1_0 iter_args(%arg9 = %9) -> (!air.async.token) {
            %12 = scf.for %arg10 = %c0 to %c8 step %c1_0 iter_args(%arg11 = %arg9) -> (!air.async.token) {
              %async_token_5, %results_6 = air.execute [%arg11] -> (i32) {
                %14 = memref.load %results[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
                air.execute_terminator %14 : i32
              }
              air.wait_all [%async_token_5] 
              %13 = arith.addi %results_6, %c3_i32 : i32
              %async_token_7 = air.execute [%async_token_5] {
                memref.store %13, %results_2[%arg8, %arg10] : memref<16x8xi32, 2 : i32>
              }
              scf.yield %async_token_7 : !air.async.token
            }
            scf.yield %12 : !air.async.token
          }
          %11 = air.channel.put async [%10]  @ChanOut0101[] (%results_2[] [] []) {id = 15 : i32} : (memref<16x8xi32, 2 : i32>)
          %async_token_3 = air.execute [%10] {
            memref.dealloc %results : memref<16x8xi32, 2 : i32>
          }
          %async_token_4 = air.execute [%11] {
            memref.dealloc %results_2 : memref<16x8xi32, 2 : i32>
          }
        }
        air.wait_all [%7]  {air.segment_end}
      }
      %6 = air.channel.get async  @ChanOut0101[] (%arg3[16, 8] [16, 8] [16, 1]) {id = 16 : i32} : (memref<32x16xi32>)
    }
    return
  }
}
