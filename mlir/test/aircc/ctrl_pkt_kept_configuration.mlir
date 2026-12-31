//===- ctrl_pkt_kept_configuration.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// Two funcs drive one device (segments of one name), so airrt-to-npu also
// gives it sequences that keep its configuration across dispatches
// (cfg_seg {keep}, run_<func> {resident}, td_seg). Those are set up and torn
// down by control packets: aircc asks aiecc for teardown between
// configurations, with the overlay's PDI load in the reconfig_init entry. A
// module of one func keeps the default (ctrl_pkt_configure.mlir), and so does
// a module configured by PDI loads.

// RUN: rm -rf %t && mkdir -p %t
// RUN: aircc %s --device=npu2 --tmpdir=%t/c --output-format=elf --ctrl-pkt-configure -v > %t/c.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/c.log
// RUN: cat %t/c/npu.*.mlir | FileCheck %s --check-prefix=IR
// RUN: aircc %s --device=npu2 --tmpdir=%t/e --output-format=elf -v > %t/e.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/e.log --check-prefix=PDI
// RUN: cat %t/e/npu.*.mlir | FileCheck %s --check-prefix=PDI-IR

// CHECK: Running aiecc with options: {{.*}} --load-pdi-to-ctrl-pkt --ctrlpkt-optimize --ctrlpkt-multicast-span=8 --reconfig-teardown --reconfig-init-entry
// IR: aie.runtime_sequence @cfg_seg(
// IR: } {keep}
// IR: aie.runtime_sequence @td_seg()
// IR: aie.runtime_sequence @run_copy(
// IR: } {resident}
// IR: aie.runtime_sequence @run_copy_again(
// Configured by PDI loads, the devices keep the plain sequences only.
// PDI: Running aiecc with options:
// PDI-NOT: --reconfig-teardown
// PDI-IR: aie.runtime_sequence @copy_again(
// PDI-IR-NOT: @cfg_seg

module {
  func.func @copy(%arg0: memref<4096xui8>, %arg1: memref<4096xui8>) {
    air.launch () in () args(%arg2=%arg0, %arg3=%arg1) : memref<4096xui8>, memref<4096xui8> {
      air.segment @seg  args(%arg4=%arg2, %arg5=%arg3) : memref<4096xui8>, memref<4096xui8> {
        %c1 = arith.constant 1 : index
        air.herd @copyherd  tile (%arg6, %arg7) in (%arg8=%c1, %arg9=%c1) args(%arg10=%arg4, %arg11=%arg5) : memref<4096xui8>, memref<4096xui8> {
          %c0 = arith.constant 0 : index
          %c4096 = arith.constant 4096 : index
          %c1024 = arith.constant 1024 : index
          scf.for %arg12 = %c0 to %c4096 step %c1024 {
            %alloc = memref.alloc() : memref<1024xui8, 2 : i32>
            %alloc_1 = memref.alloc() : memref<1024xui8, 2 : i32>
            %c1_2 = arith.constant 1 : index
            air.dma_memcpy_nd (%alloc[] [] [], %arg10[%arg12] [%c1024] [%c1_2]) : (memref<1024xui8, 2 : i32>, memref<4096xui8>)
            %c1_3 = arith.constant 1 : index
            scf.for %arg13 = %c0 to %c1024 step %c1_3 {
              %0 = memref.load %alloc[%arg13] : memref<1024xui8, 2 : i32>
              memref.store %0, %alloc_1[%arg13] : memref<1024xui8, 2 : i32>
            }
            air.dma_memcpy_nd (%arg11[%arg12] [%c1024] [%c1_2], %alloc_1[] [] []) : (memref<4096xui8>, memref<1024xui8, 2 : i32>)
            memref.dealloc %alloc : memref<1024xui8, 2 : i32>
            memref.dealloc %alloc_1 : memref<1024xui8, 2 : i32>
          }
        }
      }
    }
    return
  }
  func.func @copy_again(%arg0: memref<4096xui8>, %arg1: memref<4096xui8>) {
    air.launch () in () args(%arg2=%arg0, %arg3=%arg1) : memref<4096xui8>, memref<4096xui8> {
      air.segment @seg  args(%arg4=%arg2, %arg5=%arg3) : memref<4096xui8>, memref<4096xui8> {
        %c1 = arith.constant 1 : index
        air.herd @copyherd  tile (%arg6, %arg7) in (%arg8=%c1, %arg9=%c1) args(%arg10=%arg4, %arg11=%arg5) : memref<4096xui8>, memref<4096xui8> {
          %c0 = arith.constant 0 : index
          %c4096 = arith.constant 4096 : index
          %c1024 = arith.constant 1024 : index
          scf.for %arg12 = %c0 to %c4096 step %c1024 {
            %alloc = memref.alloc() : memref<1024xui8, 2 : i32>
            %alloc_1 = memref.alloc() : memref<1024xui8, 2 : i32>
            %c1_2 = arith.constant 1 : index
            air.dma_memcpy_nd (%alloc[] [] [], %arg10[%arg12] [%c1024] [%c1_2]) : (memref<1024xui8, 2 : i32>, memref<4096xui8>)
            %c1_3 = arith.constant 1 : index
            scf.for %arg13 = %c0 to %c1024 step %c1_3 {
              %0 = memref.load %alloc[%arg13] : memref<1024xui8, 2 : i32>
              memref.store %0, %alloc_1[%arg13] : memref<1024xui8, 2 : i32>
            }
            air.dma_memcpy_nd (%arg11[%arg12] [%c1024] [%c1_2], %alloc_1[] [] []) : (memref<4096xui8>, memref<1024xui8, 2 : i32>)
            memref.dealloc %alloc : memref<1024xui8, 2 : i32>
            memref.dealloc %alloc_1 : memref<1024xui8, 2 : i32>
          }
        }
      }
    }
    return
  }
}
