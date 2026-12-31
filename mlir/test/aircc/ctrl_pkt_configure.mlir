//===- ctrl_pkt_configure.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

// --ctrl-pkt-configure: the shim inputs leave airrt-to-npu as packet routes,
// the control overlay is generated, and aiecc loads the configuration as
// control packets in place of --expand-load-pdis. It needs a full ELF on an
// npu2 device.

// RUN: rm -rf %t && mkdir -p %t
// RUN: aircc %s --device=npu2 --tmpdir=%t/c --output-format=elf --ctrl-pkt-configure -v > %t/c.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/c.log
// RUN: cat %t/c/npu.*.mlir | FileCheck %s --check-prefix=IR
// RUN: aircc %s --device=npu2 --tmpdir=%t/e --output-format=elf -v > %t/e.log 2>&1 || true
// RUN: FileCheck %s --input-file=%t/e.log --check-prefix=PDI
// RUN: not aircc %s --device=npu2 --tmpdir=%t/x --output-format=xclbin --ctrl-pkt-configure 2>&1 | FileCheck %s --check-prefix=ERR

// CHECK: Running aiecc with options: {{.*}} --load-pdi-to-ctrl-pkt --ctrlpkt-optimize --ctrlpkt-multicast-span=8
// CHECK-NOT: --expand-load-pdis
// CHECK-NOT: --reconfig-teardown
// IR: aie.route_endpoint
// IR: aie.route from
// IR: aie.device(npu2) @ctrl_pkt_overlay
// IR: aie.shareable_with
// PDI: Running aiecc with options: {{.*}} --expand-load-pdis
// PDI-NOT: --load-pdi-to-ctrl-pkt
// ERR: --ctrl-pkt-configure needs --output-format=elf on an npu2 device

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
}
