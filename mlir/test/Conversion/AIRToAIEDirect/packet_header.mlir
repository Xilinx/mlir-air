// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A packet channel from memtiles to a memtile whose kernel-side header the
// receiver keeps (keep_pkt_header) and whose ids the channel pins: a flow
// per pinned id from each sender, the BDs carrying no id of their own (the
// data has the header). Only the receive that writes from the start of its
// buffer keeps the header.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-NOT: packet = #aie.packet_info
// CHECK: aie.packet_flow(31) {
// CHECK-NEXT: aie.packet_source<%[[S0:.*]], DMA : {{[0-9]+}}>
// CHECK-NEXT: aie.packet_dest<%[[D:.*]], DMA : {{[0-9]+}}>
// CHECK-NEXT: } {keep_pkt_header = true}
// CHECK: aie.packet_flow(30) {
// CHECK-NEXT: aie.packet_source<%[[S0]], DMA : {{[0-9]+}}>
// CHECK-NEXT: aie.packet_dest<%[[D]], DMA : {{[0-9]+}}>
// CHECK-NEXT: } {keep_pkt_header = true}
// CHECK: aie.packet_flow(31) {
// CHECK-NEXT: aie.packet_source
// CHECK-NEXT: aie.packet_dest<%[[D]], DMA : {{[0-9]+}}>
// CHECK-NEXT: }
// CHECK-NOT: keep_pkt_header
// CHECK: aie.packet_flow(30) {
// CHECK-NOT: packet = #aie.packet_info

module {
  air.channel @In [2]
  air.channel @ToMain [2] {channel_type = "npu_dma_packet", keep_pkt_header, packet_ids = [31 : i32, 30 : i32]}
  air.channel @Out [1]
  func.func @f(%arg0: memref<128xi32>, %arg1: memref<128xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<128xi32>, memref<128xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %1 = air.channel.put async @In[%c0] (%x[%c0] [%c64] [%c1_1]) {id = 1 : i32} : (memref<128xi32>)
      %2 = air.channel.put async @In[%c1_1] (%x[%c64] [%c64] [%c1_1]) {id = 2 : i32} : (memref<128xi32>)
      %3 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 3 : i32} : (memref<128xi32>)
      %4 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64_0 = arith.constant 64 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t2, %d = air.execute -> (memref<128xi32, 1 : i32>) {
          %m = memref.alloc() : memref<128xi32, 1 : i32>
          air.execute_terminator %m : memref<128xi32, 1 : i32>
        }
        %5 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.put async [%5] @ToMain[%c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.get async [%t1] @In[%c1_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.channel.put async [%7] @ToMain[%c1_0] (%b[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
        %9 = air.channel.get async [%t2] @ToMain[%c0_0] (%d[%c0_0] [%c64_0] [%c1_0]) {id = 8 : i32} : (memref<128xi32, 1 : i32>)
        %10 = air.channel.get async [%t2] @ToMain[%c1_0] (%d[%c64_0] [%c64_0] [%c1_0]) {id = 9 : i32} : (memref<128xi32, 1 : i32>)
        %11 = air.channel.put async [%9, %10] @Out[%c0_0] (%d[] [] []) {id = 10 : i32} : (memref<128xi32, 1 : i32>)
        %12 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
        }
      }
    }
    return
  }
}
