// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two sends on one channel in each of two launch iterations: the channel
// carries them in program order per iteration (offsets 0, 64, 128, 192),
// not each send for every iteration in turn.

// CHECK: aie.runtime_sequence @f
// CHECK: dma_configure_task_for @air_In_0
// CHECK-NEXT: offset = 0 len = 64
// CHECK: dma_configure_task_for @air_In_0
// CHECK-NEXT: offset = 64 len = 64
// CHECK: dma_configure_task_for @air_In_0
// CHECK-NEXT: offset = 128 len = 64
// CHECK: dma_configure_task_for @air_In_0
// CHECK-NEXT: offset = 192 len = 64

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<256xi32>, %arg1: memref<256xi32>) {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c2, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<256xi32>, memref<256xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %o0 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%l0]
      %o1 = affine.apply affine_map<()[s0] -> (s0 * 128 + 64)>()[%l0]
      %1 = air.channel.put async @In[%c0] (%x[%o0] [64] [1]) {id = 1 : i32} : (memref<256xi32>)
      %s1 = air.channel.put async [%1] @In[%c0] (%x[%o1] [64] [1]) {id = 7 : i32} : (memref<256xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[%o0] [64] [1]) {id = 2 : i32} : (memref<256xi32>)
      %s2 = air.channel.get async [%2] @Out[%c0] (%y[%o1] [64] [1]) {id = 8 : i32} : (memref<256xi32>)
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
