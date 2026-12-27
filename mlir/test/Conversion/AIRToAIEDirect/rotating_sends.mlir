// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer whose halves are filled in turn from one channel, each
// sent to its own core right after it is filled. A counting lock pair would
// let the second core's channel take the first half's turn: each half has a
// lock pair of its own, the two sends on different locks.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%[[A:[a-z_0-9]+]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = {{0|32}} len = 32)
// CHECK: aie.dma_start(MM2S
// CHECK-NOT: aie.use_lock(%[[A]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = {{0|32}} len = 32)

module {
  air.channel @In [1]
  air.channel @ToCore [1, 2]
  air.channel @Out [1, 2]
  func.func private @kernel(memref<32xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0, %c0] (%y[%c0] [%c32] [%c1_1]) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.channel.get async @Out[%c0, %c1_1] (%y[%c32] [%c32] [%c1_1]) {id = 3 : i32} : (memref<64xi32>)
      %4 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c32_0 = arith.constant 32 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %g0 = air.channel.get async [%t0] @In[%c0_0] (%a[%c0_0] [%c32_0] [%c1_0]) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %p0 = air.channel.put async [%g0] @ToCore[%c0_0, %c0_0] (%a[%c0_0] [%c32_0] [%c1_0]) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %g1 = air.channel.get async [%g0] @In[%c0_0] (%a[%c32_0] [%c32_0] [%c1_0]) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %p1 = air.channel.put async [%g1] @ToCore[%c0_0, %c1_0] (%a[%c32_0] [%c32_0] [%c1_0]) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %6 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<32xi32, 2 : i32>)
          %u1 = air.execute [%6] {
            func.call @kernel(%p) : (memref<32xi32, 2 : i32>) -> ()
          }
          %7 = air.channel.put async [%u1] @Out[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<32xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
