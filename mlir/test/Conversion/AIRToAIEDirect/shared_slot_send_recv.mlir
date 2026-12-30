// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// One core buffer the core writes and sends on one channel, then receives
// into from another: no relay (the core computes between), so each ring
// keeps its own lock pair on the buffer, as air-to-aie's do; the program's
// order keeps their transfers apart.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.mem(
// CHECK: aie.dma_start(MM2S, 0,
// CHECK: aie.use_lock(%[[SD:.*]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[BUF:[a-z0-9_]+]] : memref<64xi32, 2 : i32>
// CHECK: aie.use_lock(%[[SF:.*]], Release
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.use_lock(%[[RF:.*]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[BUF]] : memref<64xi32, 2 : i32>
// CHECK: aie.use_lock(%[[RD:.*]], Release
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[SF]], AcquireGreaterEqual
// CHECK: func.call @kernel(%[[BUF]])
// CHECK: aie.use_lock(%[[SD]], Release
// CHECK: aie.use_lock(%[[RD]], AcquireGreaterEqual
// CHECK: func.call @kernel(%[[BUF]])
// CHECK: aie.use_lock(%[[RF]], Release
module {
  air.channel @Out [1]
  air.channel @InB [1]
  air.channel @CX [1, 1]
  air.channel @CY [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %h0 = air.channel.get async @Out[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %h1 = air.channel.put async @InB[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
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
        %1 = air.channel.get async [%t0] @CX[%c0_0, %c0_0] (%a[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
        %2 = air.channel.put async [%1] @Out[%c0_0] (%a[] [] []) {id = 11 : i32} : (memref<64xi32, 1 : i32>)
        %3 = air.channel.get async [%t1] @InB[%c0_0] (%b[] [] []) {id = 12 : i32} : (memref<64xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @CY[%c0_0, %c0_0] (%b[] [] []) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4_1 = arith.constant 4 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %k0 = air.execute [%u0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %5 = air.channel.put async [%k0] @CX[%tx, %ty] (%p[] [] []) {id = 14 : i32} : (memref<64xi32, 2 : i32>)
          %6 = air.channel.get async [%5] @CY[%tx, %ty] (%p[] [] []) {id = 15 : i32} : (memref<64xi32, 2 : i32>)
          %k1 = air.execute [%6] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
      }
    }
    return
  }
}
