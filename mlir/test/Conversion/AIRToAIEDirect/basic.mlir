// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// One core between two memtile buffers: the host sends a buffer, the core
// runs a kernel on it, and the result goes back.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[SHIM:.*]] = aie.tile(0, 0)
// CHECK-DAG: %[[MEM:.*]] = aie.tile(0, 1)
// CHECK-DAG: %[[CORE:.*]] = aie.tile(0, 2)
// CHECK-DAG: aie.shim_dma_allocation @air_In_0(%[[SHIM]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_Out_0(%[[SHIM]], S2MM, 0)
// CHECK-DAG: aie.flow(%[[SHIM]], DMA : 0, %[[MEM]], DMA : 0)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : 1, %[[CORE]], DMA : 0)
// CHECK-DAG: aie.flow(%[[CORE]], DMA : 0, %[[MEM]], DMA : 1)
// CHECK-DAG: aie.flow(%[[MEM]], DMA : 0, %[[SHIM]], DMA : 0)
// CHECK: aie.memtile_dma(%[[MEM]])
// CHECK: aie.mem(%[[CORE]])
// The core waits for its input and its output slot, runs the kernel, and
// hands both back, forever.
// CHECK: aie.core(%[[CORE]])
// CHECK: ^[[LOOP:bb[0-9]+]]:
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK: cf.br ^[[LOOP]]
// CHECK: } {link_with = "kernel.o", stack_size = 2048 : i32}
// The host sends and receives one buffer each, and waits for the result.
// CHECK: aie.runtime_sequence @f(%[[X:.*]]: memref<64xi32>, %[[Y:.*]]: memref<64xi32>)
// CHECK-NOT: arith.constant
// CHECK: %[[IN:.*]] = aiex.dma_configure_task_for @air_In_0
// CHECK: aie.dma_bd(%[[X]] : memref<64xi32> offset = 0 len = 64
// CHECK: %[[OUT:.*]] = aiex.dma_configure_task_for @air_Out_0
// CHECK: aie.dma_bd(%[[Y]] : memref<64xi32> offset = 0 len = 64
// CHECK: aiex.dma_await_task(%[[OUT]])
// CHECK: func.func private @kernel

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%9, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
