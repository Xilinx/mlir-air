// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A core buffer received into in a loop, then written once more after the
// loop and sent on another channel, as air-to-aie allows: the receive's ring
// takes the buffer each turn of the loop, the send's after it.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.dma_bd(%[[BUF:[a-z0-9_]+]] : memref<64xi32, 2 : i32>
// CHECK: aie.dma_start(MM2S, 0,
// CHECK: aie.use_lock(%[[SD:.*]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[BUF]] : memref<64xi32, 2 : i32>
// CHECK: aie.use_lock(%[[SF:.*]], Release
// CHECK: aie.core(
// CHECK: scf.for
// CHECK: func.call @kernel(%[[BUF]])
// CHECK: }
// CHECK: aie.use_lock(%[[SF]], AcquireGreaterEqual
// CHECK: func.call @kernel(%[[BUF]])
// CHECK: aie.use_lock(%[[SD]], Release
module {
  air.channel @InA [1]
  air.channel @Out [1]
  air.channel @CA [1, 1]
  air.channel @CX [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %h0 = air.channel.put async @InA[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %h1 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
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
        %c4_0 = arith.constant 4 : index
        %l = scf.for %i = %c0_0 to %c4_0 step %c1_0 iter_args(%tk = %t0) -> (!air.async.token) {
          %1 = air.channel.get async [%tk] @InA[%c0_0] (%a[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
          %2 = air.channel.put async [%1] @CA[%c0_0, %c0_0] (%a[] [] []) {id = 11 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %2 : !air.async.token
        }
        %3 = air.channel.get async [%t1] @CX[%c0_0, %c0_0] (%b[] [] []) {id = 12 : i32} : (memref<64xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @Out[%c0_0] (%b[] [] []) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4_1 = arith.constant 4 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %r = scf.for %i = %c0_1 to %c4_1 step %c1_1 iter_args(%tk = %u0) -> (!air.async.token) {
            %5 = air.channel.get async [%tk] @CA[%tx, %ty] (%p[] [] []) {id = 14 : i32} : (memref<64xi32, 2 : i32>)
            %k0 = air.execute [%5] {
              func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
            }
            scf.yield %k0 : !air.async.token
          }
          %k1 = air.execute [%r] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %6 = air.channel.put async [%k1] @CX[%tx, %ty] (%p[] [] []) {id = 15 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
