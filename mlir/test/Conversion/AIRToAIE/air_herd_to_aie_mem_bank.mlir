//===- air_herd_to_aie_mem_bank.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// RUN: air-opt %s -air-to-aie='row-offset=2 col-offset=0 device=npu2' -split-input-file | FileCheck %s

// An L1 alloc with aie.mem_bank lowers to an aie.buffer with that mem_bank;
// an alloc without it gets an aie.buffer without one.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: aie.buffer(%{{.*}}) {mem_bank = 3 : i32, sym_name = "{{.*}}"} : memref<64xi32, 2>
// CHECK-DAG: aie.buffer(%{{.*}}) {sym_name = "{{.*}}"} : memref<32xi32, 2>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    air.launch (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0, %b=%arg1) : memref<64xi32>, memref<32xi32> {
      air.channel.put @in[] (%a[] [] []) : (memref<64xi32>)
      air.segment @seg {
        %c1_0 = arith.constant 1 : index
        air.herd @h tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %buf = memref.alloc() {aie.mem_bank = 3 : i32} : memref<64xi32, 2>
          %obuf = memref.alloc() : memref<32xi32, 2>
          air.channel.get @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          air.channel.put @out[] (%obuf[] [] []) : (memref<32xi32, 2>)
          memref.dealloc %buf : memref<64xi32, 2>
          memref.dealloc %obuf : memref<32xi32, 2>
        }
      }
      air.channel.get @out[] (%b[] [] []) : (memref<32xi32>)
    }
    return
  }
}

// -----

// The async form: allocs inside air.execute, two different banks.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: aie.buffer(%{{.*}}) {mem_bank = 2 : i32, sym_name = "{{.*}}"} : memref<64xi32, 2>
// CHECK-DAG: aie.buffer(%{{.*}}) {mem_bank = 1 : i32, sym_name = "{{.*}}"} : memref<32xi32, 2>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0, %b=%arg1) : memref<64xi32>, memref<32xi32> {
      %1 = air.channel.put async @in[] (%a[] [] []) : (memref<64xi32>)
      %2 = air.segment @seg async {
        %c1_0 = arith.constant 1 : index
        %3 = air.herd @h async tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) {
          %t0, %buf = air.execute -> (memref<64xi32, 2>) {
            %m = memref.alloc() {aie.mem_bank = 2 : i32} : memref<64xi32, 2>
            air.execute_terminator %m : memref<64xi32, 2>
          }
          %t1, %obuf = air.execute -> (memref<32xi32, 2>) {
            %m = memref.alloc() {aie.mem_bank = 1 : i32} : memref<32xi32, 2>
            air.execute_terminator %m : memref<32xi32, 2>
          }
          %g = air.channel.get async [%t0] @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          %p = air.channel.put async [%t1] @out[] (%obuf[] [] []) : (memref<32xi32, 2>)
          %d0 = air.execute [%g] {
            memref.dealloc %buf : memref<64xi32, 2>
          }
          %d1 = air.execute [%p] {
            memref.dealloc %obuf : memref<32xi32, 2>
          }
        }
      }
      %4 = air.channel.get async @out[] (%b[] [] []) : (memref<32xi32>)
    }
    return
  }
}
