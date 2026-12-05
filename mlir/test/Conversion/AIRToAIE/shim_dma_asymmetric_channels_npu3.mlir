//===- shim_dma_asymmetric_channels_npu3.mlir ------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// An npu3 ShimNOC has more MM2S than S2MM channels (the target model's
// counts). Keep all transfers in one far-side memtile bucket so the allocator
// must use those per-direction capacities: four inputs fit one shim LTO, while
// the third output spills to a second shim LTO.

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu3' | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// CHECK-DAG: %[[SHIM0:.*]] = aie.logical_tile<ShimNOCTile>(?, ?)
// CHECK-DAG: %[[SHIM1:.*]] = aie.logical_tile<ShimNOCTile>(?, ?)
// CHECK-NOT: aie.logical_tile<ShimNOCTile>
// CHECK-DAG: aie.shim_dma_allocation @air_in0(%[[SHIM0]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_in1(%[[SHIM0]], MM2S, 1)
// CHECK-DAG: aie.shim_dma_allocation @air_in2(%[[SHIM0]], MM2S, 2)
// CHECK-DAG: aie.shim_dma_allocation @air_in3(%[[SHIM0]], MM2S, 3)
// CHECK-DAG: aie.shim_dma_allocation @air_out0(%[[SHIM0]], S2MM, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_out1(%[[SHIM0]], S2MM, 1)
// CHECK-DAG: aie.shim_dma_allocation @air_out2(%[[SHIM1]], S2MM, 0)

module {
  air.channel @in0 [1, 1]
  air.channel @in1 [1, 1]
  air.channel @in2 [1, 1]
  air.channel @in3 [1, 1]
  air.channel @to_core [1, 1]
  air.channel @from_core [1, 1]
  air.channel @out0 [1, 1]
  air.channel @out1 [1, 1]
  air.channel @out2 [1, 1]

  func.func @asymmetric_shim_channels(
      %arg0: memref<16xi32>, %arg1: memref<16xi32>,
      %arg2: memref<16xi32>, %arg3: memref<16xi32>,
      %arg4: memref<64xi32>, %arg5: memref<64xi32>,
      %arg6: memref<64xi32>) {
    air.channel.put @in0[] (%arg0[] [] []) : (memref<16xi32>)
    air.channel.put @in1[] (%arg1[] [] []) : (memref<16xi32>)
    air.channel.put @in2[] (%arg2[] [] []) : (memref<16xi32>)
    air.channel.put @in3[] (%arg3[] [] []) : (memref<16xi32>)
    air.segment @seg {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %l2_in = memref.alloc() : memref<4x16xi32, 1>
      air.channel.get @in0[] (%l2_in[%c0, %c0] [%c1, %c16] [%c16, %c1]) : (memref<4x16xi32, 1>)
      air.channel.get @in1[] (%l2_in[%c1, %c0] [%c1, %c16] [%c16, %c1]) : (memref<4x16xi32, 1>)
      %c2 = arith.constant 2 : index
      air.channel.get @in2[] (%l2_in[%c2, %c0] [%c1, %c16] [%c16, %c1]) : (memref<4x16xi32, 1>)
      %c3 = arith.constant 3 : index
      air.channel.get @in3[] (%l2_in[%c3, %c0] [%c1, %c16] [%c16, %c1]) : (memref<4x16xi32, 1>)
      air.channel.put @to_core[] (%l2_in[] [] []) : (memref<4x16xi32, 1>)

      air.herd @h tile(%tx, %ty) in (%sx = %c1, %sy = %c1) {
        %l1_in = memref.alloc() : memref<4x16xi32, 2>
        %l1_out = memref.alloc() : memref<64xi32, 2>
        air.channel.get @to_core[%tx, %ty] (%l1_in[] [] []) : (memref<4x16xi32, 2>)
        air.channel.put @from_core[%tx, %ty] (%l1_out[] [] []) : (memref<64xi32, 2>)
        memref.dealloc %l1_in : memref<4x16xi32, 2>
        memref.dealloc %l1_out : memref<64xi32, 2>
      }

      %l2_out = memref.alloc() : memref<64xi32, 1>
      air.channel.get @from_core[] (%l2_out[] [] []) : (memref<64xi32, 1>)
      air.channel.put @out0[] (%l2_out[] [] []) : (memref<64xi32, 1>)
      air.channel.put @out1[] (%l2_out[] [] []) : (memref<64xi32, 1>)
      air.channel.put @out2[] (%l2_out[] [] []) : (memref<64xi32, 1>)
      memref.dealloc %l2_in : memref<4x16xi32, 1>
      memref.dealloc %l2_out : memref<64xi32, 1>
    }
    air.channel.get @out0[] (%arg4[] [] []) : (memref<64xi32>)
    air.channel.get @out1[] (%arg5[] [] []) : (memref<64xi32>)
    air.channel.get @out2[] (%arg6[] [] []) : (memref<64xi32>)
    return
  }
}
