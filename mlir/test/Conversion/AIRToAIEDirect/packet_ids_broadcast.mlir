// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A packet channel broadcast to three cores, its ids pinned: destination i,
// the receive of subchannel [0, i], is routed with packet_ids[i] (the kernel
// writes that id into the header), whatever order the program meets the
// receives in. Here it meets [0, 2] first, then [0, 0], then [0, 1].

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[T02:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[T12:.*]] = aie.tile(1, 2)
// CHECK-DAG: %[[T22:.*]] = aie.tile(2, 2)
// CHECK-DAG: aie.packet_flow(29) {
// CHECK-DAG: aie.packet_dest<%[[T02]], DMA : 0>
// CHECK-DAG: aie.packet_flow(31) {
// CHECK-DAG: aie.packet_dest<%[[T12]], DMA : 0>
// CHECK-DAG: aie.packet_flow(30) {
// CHECK-DAG: aie.packet_dest<%[[T22]], DMA : 0>

module {
  air.channel @In [1]
  air.channel @B [1, 1] {broadcast_shape = [1 : index, 3 : index], channel_type = "npu_dma_packet", packet_ids = [31 : i32, 30 : i32, 29 : i32]}
  func.func @f(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %3 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 2 : i32} : (memref<64xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @B[%c0_0, %c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.herd @r2 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c2_1 = arith.constant 2 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %6 = air.channel.get async [%u] @B[%c0_1, %c2_1] (%q[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
        }
        %7 = air.herd @r0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 4 : i32, x_loc = 1 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %8 = air.channel.get async [%u] @B[%c0_1, %c0_1] (%q[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
        }
        %9 = air.herd @r1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 5 : i32, x_loc = 2 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %10 = air.channel.get async [%u] @B[%c0_1, %c1_1] (%q[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
