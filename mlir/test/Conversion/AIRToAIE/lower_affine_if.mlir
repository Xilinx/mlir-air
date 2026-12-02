//===- lower_affine_if.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2022, Xilinx Inc. All rights reserved.
// Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie | FileCheck %s
// CHECK: [[T_0_0:%.*]] = aie.tile(1, 1)
// CHECK: [[T_1_0:%.*]] = aie.tile(2, 1)
// CHECK: [[T_0_1:%.*]] = aie.tile(1, 2)
// CHECK: [[T_1_1:%.*]] = aie.tile(2, 2)
// Each core adds the constants its tile folds to; cores that fold to the same
// constant share the func that adds it.
// CHECK: [[C_1_1:%.*]] = aie.core([[T_1_1]])
// CHECK: func.call @[[ADD6:__air_core_compute_shared_[0-9]+]](
// CHECK: func.call @[[ADD10:__air_core_compute_shared_[0-9]+]](
// CHECK: aie.end
// CHECK: [[C_0_1:%.*]] = aie.core([[T_0_1]])
// CHECK: func.call @[[ADD6]](
// CHECK: func.call @[[ADD8:__air_core_compute_shared_[0-9]+]](
// CHECK: aie.end
// CHECK: [[C_1_0:%.*]] = aie.core([[T_1_0]])
// CHECK: func.call @[[ADD4:__air_core_compute_shared_[0-9]+]](
// CHECK: func.call @[[ADD10]](
// CHECK: aie.end
// CHECK: [[C_0_0:%.*]] = aie.core([[T_0_0]])
// CHECK: func.call @[[ADD4]](
// CHECK: func.call @[[ADD8]](
// CHECK: aie.end
// CHECK: func.func private @[[ADD6]](
// CHECK-NEXT: arith.constant 6 : i32
// CHECK: func.func private @[[ADD10]](
// CHECK-NEXT: arith.constant 10 : i32
// CHECK: func.func private @[[ADD8]](
// CHECK-NEXT: arith.constant 8 : i32
// CHECK: func.func private @[[ADD4]](
// CHECK-NEXT: arith.constant 4 : i32
#map0 = affine_map<()[s0] -> (s0 * 32)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#set0 = affine_set<()[s0, s1] : (s0 >= 0, s1 == 0)>
#set1 = affine_set<()[s0, s1] : (s0 >= 0, s1 - 1 == 0)>
#set2 = affine_set<()[s0, s1] : (s0 == 0, s1 >= 0)>
#set3 = affine_set<()[s0, s1] : (s0 - 1 == 0, s1 >= 0)>
module attributes {torch.debug_module_name = "mmult"} {
  func.func @forward(%arg0: memref<64x64xi32>, %arg1: memref<64x64xi32>, %arg2: memref<64x64xi32>) {
    %c2 = arith.constant 2 : index
    %c0_i32 = arith.constant 0 : i32
    %0 = memref.alloc() alignment = 128 : memref<64x64xi32>
    linalg.fill ins(%c0_i32 : i32) outs(%0 : memref<64x64xi32>)
    air.herd  tile (%arg3, %arg4) in (%arg5=%c2, %arg6=%c2) args(%arg7=%arg0, %arg8=%arg1, %arg9=%0) : memref<64x64xi32>, memref<64x64xi32>, memref<64x64xi32> attributes {sym_name = "herd_0"} {
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c32 = arith.constant 32 : index
      %c10_i32 = arith.constant 10 : i32
      %c8_i32 = arith.constant 8 : i32
      %c6_i32 = arith.constant 6 : i32
      %c4_i32 = arith.constant 4 : i32
      %1 = affine.apply #map0()[%arg3]
      %2 = affine.apply #map0()[%arg4]
      %3 = memref.alloc() : memref<32x32xi32, 2>
      %4 = memref.alloc() : memref<32x32xi32, 2>
      affine.if #set0()[%arg3, %arg4] {
        linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xi32, 2>) outs(%3 : memref<32x32xi32, 2>) {
        ^bb0(%arg10: i32, %arg11: i32):
          %8 = arith.addi %arg10, %c4_i32 : i32
          linalg.yield %8 : i32
        }
      } else {
        linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xi32, 2>) outs(%3 : memref<32x32xi32, 2>) {
        ^bb0(%arg10: i32, %arg11: i32):
          %8 = arith.addi %arg10, %c6_i32 : i32
          linalg.yield %8 : i32
        }
      }
      affine.if #set2()[%arg3, %arg4] {
        linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xi32, 2>) outs(%3 : memref<32x32xi32, 2>) {
        ^bb0(%arg10: i32, %arg11: i32):
          %8 = arith.addi %arg10, %c8_i32 : i32
          linalg.yield %8 : i32
        }
      } else {
        linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%4 : memref<32x32xi32, 2>) outs(%3 : memref<32x32xi32, 2>) {
        ^bb0(%arg10: i32, %arg11: i32):
          %8 = arith.addi %arg10, %c10_i32 : i32
          linalg.yield %8 : i32
        }
      }
    }
    return
  }
}

