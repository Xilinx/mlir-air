// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two cores' results land in interleaved columns of one host buffer. The
// receives share an extent but no element, so the second does not wait for
// the first: the cores make their results together, and a core whose
// receive has not started would stall the other's.

// CHECK: aie.runtime_sequence @f(%[[Y:.*]]: memref<8x8xi32>)
// CHECK: %[[A:.*]] = aiex.dma_configure_task_for @air_Out_0_0
// CHECK: aiex.dma_start_task(%[[A]])
// CHECK-NOT: aiex.dma_await_task
// CHECK: %[[B:.*]] = aiex.dma_configure_task_for @air_Out_0_1
// CHECK: aiex.dma_start_task(%[[B]])
// CHECK-DAG: aiex.dma_await_task(%[[A]])
// CHECK-DAG: aiex.dma_await_task(%[[B]])

module {
  air.channel @Out [1, 2]
  func.func private @kernel(memref<32xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<8x8xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<8x8xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %1 = air.channel.get async @Out[%c0, %c0] (%y[%c0, %c0] [8, 4] [8, 1]) {id = 1 : i32} : (memref<8x8xi32>)
      %c4 = arith.constant 4 : index
      %2 = air.channel.get async [%1] @Out[%c0, %c1_0] (%y[%c0, %c4] [8, 4] [8, 1]) {id = 2 : i32} : (memref<8x8xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %4 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_1, %sy=%c2) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %u1 = air.execute [%u0] {
            func.call @kernel(%p) : (memref<32xi32, 2 : i32>) -> ()
          }
          %5 = air.channel.put async [%u1] @Out[%tx, %ty] (%p[] [] []) {id = 3 : i32} : (memref<32xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
