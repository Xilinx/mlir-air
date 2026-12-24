// RUN: air-opt %s -air-to-aie-direct='device=npu3 output-elf=true' | FileCheck %s

// AIE4: a host transfer over the launch's iterations takes three address
// dims and an iteration, as on AIE2, though the shim BD has a fourth
// address dim: the BD's length is that of the lower three.

// CHECK: aie.dma_bd(%arg0 : memref<16x16xi32> offset = 0 len = 128 sizes = [2, 2, 8, 8] strides = [128, 8, 16, 1])

module {
  air.channel @In [1]
  air.channel @Out [1]
  func.func @f(%x: memref<16x16xi32>, %y: memref<16x16xi32>) {
    %c2 = arith.constant 2 : index
    %0 = air.launch async (%i, %j) in (%l2=%c2, %l3=%c2) args(%a=%x, %b=%y) : memref<16x16xi32>, memref<16x16xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c16 = arith.constant 16 : index
      %oi = arith.muli %i, %c8 : index
      %oj = arith.muli %j, %c8 : index
      %p = air.channel.put async @In[%c0] (%a[%oi, %oj] [%c8, %c8] [%c16, %c1_1]) {id = 1 : i32} : (memref<16x16xi32>)
      %g = air.channel.get async @Out[%c0] (%b[%oi, %oj] [%c8, %c8] [%c16, %c1_1]) {id = 2 : i32} : (memref<16x16xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 1 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t, %m = air.execute -> (memref<64xi32, 1 : i32>) {
          %al = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %al : memref<64xi32, 1 : i32>
        }
        %r = air.channel.get async [%t] @In[%c0_0] (%m[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c7 = arith.constant 7 : i32
          %u, %q = air.execute -> (memref<16xi32, 2 : i32>) {
            %al = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %al : memref<16xi32, 2 : i32>
          }
          memref.store %c7, %q[%c0_1] : memref<16xi32, 2 : i32>
        }
        %w = air.channel.put async [%r] @Out[%c0_0] (%m[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
      }
    }
    return
  }
}
