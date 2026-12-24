// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A packet channel two memtile buffers send on, to one receiver: each buffer
// sends on its own DMA channel, a flow from each under the one id they share.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.packet_flow([[ID:[0-9]+]]) {
// CHECK-NEXT: aie.packet_source<%[[A:.*]], DMA : [[SA:[0-9]+]]>
// CHECK-NEXT: aie.packet_dest<%[[D:.*]], DMA : [[CH:[0-9]+]]>
// CHECK: aie.packet_flow([[ID]]) {
// CHECK-NEXT: aie.packet_source<%[[A]], DMA : [[SB:[0-9]+]]>
// CHECK-NEXT: aie.packet_dest<%[[D]], DMA : [[CH]]>

module {
  air.channel @In [2]
  air.channel @Mix [] {channel_type = "npu_dma_packet"}
  air.channel @Out [1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %1 = air.channel.put async @In[%c0] (%x[%c0] [%c32] [%c1_1]) {id = 1 : i32} : (memref<64xi32>)
      %p1 = air.channel.put async @In[%c1_1] (%x[%c32] [%c32] [%c1_1]) {id = 9 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64 = arith.constant 64 : index
        %t0, %a = air.execute -> (memref<32xi32, 1 : i32>) {
          %m = memref.alloc() : memref<32xi32, 1 : i32>
          air.execute_terminator %m : memref<32xi32, 1 : i32>
        }
        %t3, %e = air.execute -> (memref<32xi32, 1 : i32>) {
          %m = memref.alloc() : memref<32xi32, 1 : i32>
          air.execute_terminator %m : memref<32xi32, 1 : i32>
        }
        %t1, %d = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %c32_0 = arith.constant 32 : index
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<32xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @Mix[] (%a[] [] []) {id = 4 : i32} : (memref<32xi32, 1 : i32>)
        %g2 = air.channel.get async [%t3] @In[%c1_0] (%e[] [] []) {id = 10 : i32} : (memref<32xi32, 1 : i32>)
        %p2 = air.channel.put async [%g2, %5] @Mix[] (%e[] [] []) {id = 11 : i32} : (memref<32xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @Mix[] (%d[%c0_0] [%c32_0] [%c1_0]) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.get async [%6] @Mix[] (%d[%c32_0] [%c32_0] [%c1_0]) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.channel.put async [%7] @Out[%c0_0] (%d[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
        %9 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        }
      }
    }
    return
  }
}
