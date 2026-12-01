//===- fuse_alloc_dealloc.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt -air-fuse-alloc-dealloc %s | FileCheck %s

// Fuse allocs and deallocs into the inner-most region that contains all uses of the memref.

module {

// Fuse alloc/dealloc into an scf.for.

// CHECK-LABEL:   @func0
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.channel.put
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }

  func.func @func0() {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %async_token_0, %results_1 = air.execute -> (memref<4x1x64x64xbf16>) {
      %alloc = memref.alloc() : memref<4x1x64x64xbf16>
      air.execute_terminator %alloc : memref<4x1x64x64xbf16>
    }
    %5 = scf.for %arg7 = %c0 to %c512 step %c256 iter_args(%arg8 = %async_token_0) -> (!air.async.token) {
      %6 = air.channel.put async [%arg8]  @channel_0[] (%results_1[] [] []) : (memref<4x1x64x64xbf16>)
      scf.yield %6 : !air.async.token
    }
    %async_token_2 = air.execute [%5] {
      memref.dealloc %results_1 : memref<4x1x64x64xbf16>
    }
    return
  }

// Fuse alloc/dealloc into an scf.for loop nest.

// CHECK-LABEL:   @func1
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.channel.put
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   }

  func.func @func1() {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %async_token_0, %results_1 = air.execute -> (memref<4x1x64x64xbf16>) {
      %alloc = memref.alloc() : memref<4x1x64x64xbf16>
      air.execute_terminator %alloc : memref<4x1x64x64xbf16>
    }
    %4 = scf.for %arg5 = %c0 to %c512 step %c256 iter_args(%arg6 = %async_token_0) -> (!air.async.token) {
      %5 = scf.for %arg7 = %c0 to %c512 step %c256 iter_args(%arg8 = %arg6) -> (!air.async.token) {
        %6 = air.channel.put async [%arg8]  @channel_0[] (%results_1[] [] []) : (memref<4x1x64x64xbf16>)
        scf.yield %6 : !air.async.token
      }
      scf.yield %5 : !air.async.token
    }
    %async_token_2 = air.execute [%4] {
      memref.dealloc %results_1 : memref<4x1x64x64xbf16>
    }
    return
  }

// Two loop nests.

// CHECK-LABEL:   @func2
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.channel.put
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   }
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.channel.put
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   }

  func.func @func2() {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %async_token_0, %results_1 = air.execute -> (memref<4x1x64x64xbf16>) {
      %alloc = memref.alloc() : memref<4x1x64x64xbf16>
      air.execute_terminator %alloc : memref<4x1x64x64xbf16>
    }
    %async_token_2, %results_3 = air.execute -> (memref<4x1x64x64xbf16>) {
      %alloc = memref.alloc() : memref<4x1x64x64xbf16>
      air.execute_terminator %alloc : memref<4x1x64x64xbf16>
    }
    %4 = scf.for %arg5 = %c0 to %c512 step %c256 iter_args(%arg6 = %async_token_0) -> (!air.async.token) {
      %5 = scf.for %arg7 = %c0 to %c512 step %c256 iter_args(%arg8 = %arg6) -> (!air.async.token) {
        %6 = air.channel.put async [%arg8]  @channel_0[] (%results_1[] [] []) : (memref<4x1x64x64xbf16>)
        scf.yield %6 : !air.async.token
      }
      scf.yield %5 : !air.async.token
    }
    %7 = scf.for %arg5 = %c0 to %c512 step %c256 iter_args(%arg6 = %async_token_2) -> (!air.async.token) {
      %5 = scf.for %arg7 = %c0 to %c512 step %c256 iter_args(%arg8 = %arg6) -> (!air.async.token) {
        %6 = air.channel.put async [%arg8]  @channel_1[] (%results_3[] [] []) : (memref<4x1x64x64xbf16>)
        scf.yield %6 : !air.async.token
      }
      scf.yield %5 : !air.async.token
    }
    %async_token_4 = air.execute [%4] {
      memref.dealloc %results_1 : memref<4x1x64x64xbf16>
    }
    %async_token_5 = air.execute [%7] {
      memref.dealloc %results_3 : memref<4x1x64x64xbf16>
    }
    return
  }

// Two loop nests (non-async version).

// CHECK-LABEL:   @func3
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   memref.alloc()
// CHECK:   air.channel.put
// CHECK:   memref.dealloc
// CHECK:   }
// CHECK:   }
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   memref.alloc()
// CHECK:   air.channel.put
// CHECK:   memref.dealloc
// CHECK:   }
// CHECK:   }

  func.func @func3() {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %results_1 = memref.alloc() : memref<4x1x64x64xbf16>
    %results_3 = memref.alloc() : memref<4x1x64x64xbf16>
    scf.for %arg5 = %c0 to %c512 step %c256 {
      scf.for %arg7 = %c0 to %c512 step %c256 {
        air.channel.put @channel_0[] (%results_1[] [] []) : (memref<4x1x64x64xbf16>)
      }
    }
    scf.for %arg5 = %c0 to %c512 step %c256 {
      scf.for %arg7 = %c0 to %c512 step %c256 {
        air.channel.put @channel_1[] (%results_3[] [] []) : (memref<4x1x64x64xbf16>)
      }
    }
    memref.dealloc %results_1 : memref<4x1x64x64xbf16>
    memref.dealloc %results_3 : memref<4x1x64x64xbf16>
    return
  }

// Fuse alloc/dealloc into air.herd.

// CHECK-LABEL:   @func4
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   linalg.fill
// CHECK-NEXT:   }
// CHECK:   scf.for{{.*}}{
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   linalg.fill
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   linalg.fill
// CHECK-NEXT:   }
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   }

  func.func @func4() {

    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c256 = arith.constant 256 : index
    %async_token, %results = air.execute -> (memref<4x4x16x16x4x4xbf16, 2 : i32>) {
      %alloc = memref.alloc() : memref<4x4x16x16x4x4xbf16, 2 : i32>
      air.execute_terminator %alloc : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    %3 = air.herd @herd_0 async [%async_token]  tile (%arg5, %arg6) in (%arg7=%c4, %arg8=%c4) args(%arg9=%results) : memref<4x4x16x16x4x4xbf16, 2 : i32> attributes {id = 4 : i32, link_with = "mm.o"} {
      %c1_4 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %cst = arith.constant 0.000000e+00 : bf16
      %c256_5 = arith.constant 256 : index
      %c0_6 = arith.constant 0 : index
      %c512_7 = arith.constant 512 : index
      %5 = air.wait_all async 
      %6 = scf.for %arg10 = %c0_6 to %c512_7 step %c256_5 iter_args(%arg11 = %5) -> (!air.async.token) {
        %7 = scf.for %arg12 = %c0_6 to %c512_7 step %c256_5 iter_args(%arg13 = %arg11) -> (!air.async.token) {
          %subview = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
          %async_token_8 = air.execute [%arg13] {
            linalg.fill ins(%cst : bf16) outs(%subview : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
          }
          %9 = scf.for %arg14 = %c0_6 to %c8 step %c1_4 iter_args(%arg15 = %async_token_8) -> (!air.async.token) {
            %subview_11 = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
            %async_token_12 = air.execute [%arg15] {
              linalg.fill ins(%cst : bf16) outs(%subview_11 : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
            }
            scf.yield %async_token_12 : !air.async.token
          }
          %subview_9 = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
          %async_token_10 = air.execute [%9] {
            linalg.fill ins(%cst : bf16) outs(%subview_9 : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
          }
          %8 = air.wait_all async [%async_token_10]
          scf.yield %8 : !air.async.token
        }
        scf.yield %7 : !air.async.token
      }
    }
    %async_token_2 = air.execute [%3] {
      memref.dealloc %results : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    return
  }

// Fuse into air.herd (non-async version).

// CHECK-LABEL:   @func5
// CHECK:   scf.for{{.*}}{
// CHECK:   scf.for{{.*}}{
// CHECK:   memref.alloc()
// CHECK:   linalg.fill
// CHECK:   scf.for{{.*}}{
// CHECK:   linalg.fill
// CHECK:   }
// CHECK:   linalg.fill
// CHECK:   memref.dealloc
// CHECK:   }
// CHECK:   }

  func.func @func5() {

    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c256 = arith.constant 256 : index
    %results = memref.alloc() : memref<4x4x16x16x4x4xbf16, 2 : i32>
    air.herd @herd_0 tile (%arg5, %arg6) in (%arg7=%c4, %arg8=%c4) args(%arg9=%results) : memref<4x4x16x16x4x4xbf16, 2 : i32> attributes {id = 4 : i32, link_with = "mm.o"} {
      %c1_4 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %cst = arith.constant 0.000000e+00 : bf16
      %c256_5 = arith.constant 256 : index
      %c0_6 = arith.constant 0 : index
      %c512_7 = arith.constant 512 : index
      %5 = air.wait_all async 
      scf.for %arg10 = %c0_6 to %c512_7 step %c256_5 {
        scf.for %arg12 = %c0_6 to %c512_7 step %c256_5 {
          %subview = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
          linalg.fill ins(%cst : bf16) outs(%subview : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
          scf.for %arg14 = %c0_6 to %c8 step %c1_4 {
            %subview_11 = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
            linalg.fill ins(%cst : bf16) outs(%subview_11 : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
          }
          %subview_9 = memref.subview %arg9[%arg5, %arg6, 0, 0, 0, 0] [1, 1, 16, 16, 4, 4] [1, 1, 1, 1, 1, 1] : memref<4x4x16x16x4x4xbf16, 2 : i32> to memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>
          linalg.fill ins(%cst : bf16) outs(%subview_9 : memref<1x1x16x16x4x4xbf16, strided<[16384, 4096, 256, 16, 4, 1], offset: ?>, 2 : i32>)
        }
      }
    }
    memref.dealloc %results : memref<4x4x16x16x4x4xbf16, 2 : i32>
    return
  }

// Check if dealloc's dependencies get preserved. The herd is one core: every
// core of a larger herd filling the whole shared buffer would race.

// CHECK-LABEL:   @func6
// CHECK:   %[[VALUE0:.*]], %{{.*}} = air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   %[[VALUE1:.*]] = air.execute{{.*}}{
// CHECK-NEXT:   linalg.fill
// CHECK-NEXT:   }
// CHECK:   air.execute [%[[VALUE1]]] {
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }

  func.func @func6() {

    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c256 = arith.constant 256 : index
    %wait_all = air.wait_all async
    %async_token, %results = air.execute [%wait_all] -> (memref<4x4x16x16x4x4xbf16, 2 : i32>) {
      %alloc = memref.alloc() : memref<4x4x16x16x4x4xbf16, 2 : i32>
      air.execute_terminator %alloc : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    %3 = air.herd @herd_0 async [%async_token]  tile (%arg5, %arg6) in (%arg7=%c1, %arg8=%c1) args(%arg9=%results) : memref<4x4x16x16x4x4xbf16, 2 : i32> attributes {id = 4 : i32, link_with = "mm.o"} {
      %c1_4 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %cst = arith.constant 0.000000e+00 : bf16
      %c256_5 = arith.constant 256 : index
      %c0_6 = arith.constant 0 : index
      %c512_7 = arith.constant 512 : index
      %async_token_8 = air.execute {
        linalg.fill ins(%cst : bf16) outs(%arg9 : memref<4x4x16x16x4x4xbf16, 2 : i32>)
      }
    }
    %async_token_2 = air.execute [%3, %async_token] {
      memref.dealloc %results : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    return
  }

// Scf.for nested inside an air.herd.
  
// CHECK-LABEL:   @func7
// CHECK:   scf.for{{.*}}{
// CHECK:   %[[VALUE0:.*]], %{{.*}} = air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   %[[VALUE1:.*]] = air.execute [%[[VALUE0]], %{{.*}}] {
// CHECK-NEXT:   linalg.fill
// CHECK-NEXT:   }
// CHECK:   air.execute{{.*}} [%[[VALUE1]]] {
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }

  func.func @func7() {

    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c256 = arith.constant 256 : index
    %wait_all = air.wait_all async
    %async_token, %results = air.execute [%wait_all] -> (memref<4x4x16x16x4x4xbf16, 2 : i32>) {
      %alloc = memref.alloc() : memref<4x4x16x16x4x4xbf16, 2 : i32>
      air.execute_terminator %alloc : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    %3 = air.herd @herd_0 async [%async_token]  tile (%arg5, %arg6) in (%arg7=%c1, %arg8=%c1) args(%arg9=%results) : memref<4x4x16x16x4x4xbf16, 2 : i32> attributes {id = 4 : i32, link_with = "mm.o"} {
      %c1_4 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %cst = arith.constant 0.000000e+00 : bf16
      %c256_5 = arith.constant 256 : index
      %c0_6 = arith.constant 0 : index
      %c512_7 = arith.constant 512 : index
      %5 = air.wait_all async 
      %6 = scf.for %arg10 = %c0_6 to %c512_7 step %c256_5 iter_args(%arg11 = %5) -> (!air.async.token) {
        %async_token_8 = air.execute [%arg11] {
          linalg.fill ins(%cst : bf16) outs(%arg9 : memref<4x4x16x16x4x4xbf16, 2 : i32>)
        }
        scf.yield %async_token_8 : !air.async.token
      }
    }
    %async_token_2 = air.execute [%3, %async_token] {
      memref.dealloc %results : memref<4x4x16x16x4x4xbf16, 2 : i32>
    }
    return
  }

// Check that the stand-in left where a sunk dealloc used to be keeps that
// dealloc's dependences.
//
// The dealloc waits on the inner scf.for, and its token is what the outer
// scf.for yields. Sinking the dealloc into the inner loop drops that
// dependence from the dealloc itself -- it cannot wait on the loop it now
// lives in -- so the air.wait_all standing in its place has to carry it
// instead. An empty stand-in would leave the outer loop yielding a token that
// does not depend on its own body.

// CHECK-LABEL:   @func8
// CHECK:   scf.for
// CHECK:   %[[INNER:.*]] = scf.for
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.alloc()
// CHECK-NEXT:   air.execute_terminator
// CHECK-NEXT:   }
// CHECK:   air.channel.get
// CHECK:   air.execute{{.*}}{
// CHECK-NEXT:   memref.dealloc
// CHECK-NEXT:   }
// CHECK:   }
// CHECK:   %[[STANDIN:.*]] = air.wait_all async [%[[INNER]]]
// CHECK:   scf.yield %[[STANDIN]]

  func.func @func8() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = air.wait_all async
    %0 = scf.for %arg0 = %c0 to %c2 step %c1 iter_args(%arg1 = %init) -> (!air.async.token) {
      %async_token, %results = air.execute [%arg1] -> (memref<64xbf16, 2 : i32>) {
        %alloc = memref.alloc() : memref<64xbf16, 2 : i32>
        air.execute_terminator %alloc : memref<64xbf16, 2 : i32>
      }
      %inner = scf.for %arg2 = %c0 to %c2 step %c1 iter_args(%arg3 = %async_token) -> (!air.async.token) {
        %get = air.channel.get async [%arg3] @channel_0[] (%results[] [] []) : (memref<64xbf16, 2 : i32>)
        scf.yield %get : !air.async.token
      }
      %dealloc = air.execute [%inner] {
        memref.dealloc %results : memref<64xbf16, 2 : i32>
      }
      scf.yield %dealloc : !air.async.token
    }
    return
  }

// One value feeds two herd operands. Each body argument keeps its own use.

// CHECK-LABEL:   @func9
// CHECK:   air.herd @herd_0 async tile ({{.*}}) in ({{.*}}) args(%[[A:.*]]=%arg0, %[[B:.*]]=%arg0) : i32, i32
// CHECK:   memref.alloc()
// CHECK:   memref.store %[[A]], %{{.*}}[%{{.*}}]
// CHECK:   memref.store %[[B]], %{{.*}}[%{{.*}}]

  func.func @func9(%arg0: i32) {
    %c1 = arith.constant 1 : index
    %async_token, %results = air.execute -> (memref<2xi32, 2 : i32>) {
      %alloc = memref.alloc() : memref<2xi32, 2 : i32>
      air.execute_terminator %alloc : memref<2xi32, 2 : i32>
    }
    %0 = air.herd @herd_0 async [%async_token] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%buf=%results, %a=%arg0, %b=%arg0) : memref<2xi32, 2 : i32>, i32, i32 {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      memref.store %a, %buf[%c0] : memref<2xi32, 2 : i32>
      memref.store %b, %buf[%c1_0] : memref<2xi32, 2 : i32>
    }
    return
  }

// The sunk buffer feeds two operands, interleaved with the ones that stay.
// Both buffer arguments become the alloc; the rest keep their order.

// CHECK-LABEL:   @func10
// CHECK:   air.herd @herd_0 async tile ({{.*}}) in ({{.*}}) args(%[[A:.*]]=%arg0, %[[B:.*]]=%arg1, %[[C:.*]]=%arg0) : i32, i32, i32
// CHECK:   %{{.*}}, %[[BUF:.*]] = air.execute
// CHECK-NEXT:   memref.alloc()
// CHECK:   memref.store %[[A]], %[[BUF]][%{{.*}}]
// CHECK:   memref.store %[[B]], %[[BUF]][%{{.*}}]
// CHECK:   memref.store %[[C]], %[[BUF]][%{{.*}}]

  func.func @func10(%arg0: i32, %arg1: i32) {
    %c1 = arith.constant 1 : index
    %async_token, %results = air.execute -> (memref<3xi32, 2 : i32>) {
      %alloc = memref.alloc() : memref<3xi32, 2 : i32>
      air.execute_terminator %alloc : memref<3xi32, 2 : i32>
    }
    %0 = air.herd @herd_0 async [%async_token] tile (%tx, %ty) in (%sx=%c1, %sy=%c1) args(%a=%arg0, %buf=%results, %b=%arg1, %buf2=%results, %c=%arg0) : i32, memref<3xi32, 2 : i32>, i32, memref<3xi32, 2 : i32>, i32 {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      memref.store %a, %buf[%c0] : memref<3xi32, 2 : i32>
      memref.store %b, %buf2[%c1_0] : memref<3xi32, 2 : i32>
      memref.store %c, %buf[%c2] : memref<3xi32, 2 : i32>
    }
    return
  }

// Same remapping for air.segment.

// CHECK-LABEL:   @func11
// CHECK:   air.segment @segment_0 async args(%[[A:.*]]=%arg0, %[[B:.*]]=%arg0) : i32, i32
// CHECK:   memref.alloc()
// CHECK:   memref.store %[[A]], %{{.*}}[%{{.*}}]
// CHECK:   memref.store %[[B]], %{{.*}}[%{{.*}}]

  func.func @func11(%arg0: i32) {
    %async_token, %results = air.execute -> (memref<2xi32, 1 : i32>) {
      %alloc = memref.alloc() : memref<2xi32, 1 : i32>
      air.execute_terminator %alloc : memref<2xi32, 1 : i32>
    }
    %0 = air.segment @segment_0 async [%async_token] args(%buf=%results, %a=%arg0, %b=%arg0) : memref<2xi32, 1 : i32>, i32, i32 {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      memref.store %a, %buf[%c0] : memref<2xi32, 1 : i32>
      memref.store %b, %buf[%c1] : memref<2xi32, 1 : i32>
    }
    return
  }
}
