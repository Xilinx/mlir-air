// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A core with three sends and two MM2S channels: its two packet sends share
// one channel, whose BDs take turns in program order, each with its own
// packet id.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.packet_flow([[P1:[0-9]+]]) {
// CHECK-NEXT: aie.packet_source<%{{.*}}tile_0_2, DMA : [[CH:[0-9]+]]>
// CHECK: aie.packet_flow([[P2:[0-9]+]]) {
// CHECK-NEXT: aie.packet_source<%{{.*}}tile_0_2, DMA : [[CH]]>
// CHECK: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_start(MM2S, [[CH]], ^bb[[B:[0-9]+]],
// CHECK: ^bb[[B]]:
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[P1]]>}
// CHECK: aie.next_bd ^bb[[N:[0-9]+]]
// CHECK: ^bb[[N]]:
// CHECK: aie.dma_bd({{.*}}) {packet = #aie.packet_info<pkt_id = [[P2]]>}
// CHECK: aie.next_bd ^bb[[B]]

module {
  air.channel @P1 [] {channel_type = "npu_dma_packet"}
  air.channel @P2 [] {channel_type = "npu_dma_packet"}
  air.channel @S [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 1 : i32} : (memref<192xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64 = arith.constant 64 : index
        %c128 = arith.constant 128 : index
        %t0, %d = air.execute -> (memref<192xi32, 1 : i32>) {
          %m = memref.alloc() : memref<192xi32, 1 : i32>
          air.execute_terminator %m : memref<192xi32, 1 : i32>
        }
        %3 = air.channel.get async [%t0] @P1[] (%d[%c0_0] [%c64] [%c1_0]) {id = 2 : i32} : (memref<192xi32, 1 : i32>)
        %4 = air.channel.get async [%3] @P2[] (%d[%c64] [%c64] [%c1_0]) {id = 3 : i32} : (memref<192xi32, 1 : i32>)
        %5 = air.channel.get async [%4] @S[%c0_0, %c0_0] (%d[%c128] [%c64] [%c1_0]) {id = 4 : i32} : (memref<192xi32, 1 : i32>)
        %6 = air.channel.put async [%5] @Out[%c0_0] (%d[] [] []) {id = 5 : i32} : (memref<192xi32, 1 : i32>)
        %7 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %q1 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q2 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u2, %q3 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u3 = air.execute [%u0, %u1, %u2] {
            func.call @kernel(%q1, %q2, %q3) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %8 = air.channel.put async [%u3] @P1[] (%q1[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
          %9 = air.channel.put async [%u3] @P2[] (%q2[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %10 = air.channel.put async [%u3] @S[%tx, %ty] (%q3[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
