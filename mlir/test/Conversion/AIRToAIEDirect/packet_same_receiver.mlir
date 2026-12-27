// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two packet channels from the host into one core, which receives them on
// one DMA channel (its other takes a third stream). Their senders share one
// shim channel: on two, their packets would reach the core's channel in any
// order, and one stream filling it while the core waits for the other could
// deadlock.

// CHECK: aie.packet_flow({{[0-9]+}}) {
// CHECK-NEXT: aie.packet_source<%[[SHIM:.*]], DMA : [[CH:[0-9]+]]>
// CHECK-NEXT: aie.packet_dest<%[[CORE:.*]], DMA : [[IN:[0-9]+]]>
// CHECK: aie.packet_flow({{[0-9]+}}) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], DMA : [[CH]]>
// CHECK-NEXT: aie.packet_dest<%[[CORE]], DMA : [[IN]]>

module {
  air.channel @A [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @B [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @C [1, 1]
  air.channel @Out [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %z=%arg2, %w=%arg3) : memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @A[%c0, %c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.put async @B[%c0, %c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.channel.put async @C[%c0, %c0] (%z[] [] []) {id = 3 : i32} : (memref<64xi32>)
      %4 = air.channel.get async @Out[%c0, %c0] (%w[] [] []) {id = 4 : i32} : (memref<64xi32>)
      %5 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %6 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %r = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u2, %s = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u3, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %7 = air.channel.get async [%u0] @A[%tx, %ty] (%p[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
          %8 = air.channel.get async [%u1, %7] @B[%tx, %ty] (%r[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
          %9 = air.channel.get async [%u2] @C[%tx, %ty] (%s[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u4 = air.execute [%8, %9, %u3] {
            func.call @kernel(%p, %r, %s, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %10 = air.channel.put async [%u4] @Out[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
