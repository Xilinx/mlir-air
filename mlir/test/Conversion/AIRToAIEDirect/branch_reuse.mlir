// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A branch on data: one block receives twice into one buffer, the other
// into two buffers, the second allocated after the first is freed. That
// block never holds both, so they are one buffer, and both blocks then
// make the same transfers into one buffer: the DMA's one BD serves both.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0, ^bb[[B:[0-9]+]],
// CHECK: ^bb[[B]]:
// CHECK: aie.dma_bd(%[[BUF:.*]] : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd ^bb[[B]]
// CHECK: aie.core
// CHECK: case 0 {
// CHECK: func.call @kernel(%[[BUF]]
// CHECK: default {
// CHECK: func.call @kernel2(%[[BUF]]
// CHECK: func.call @kernel2(%[[BUF]]

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func private @kernel2(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %n: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %ln=%n) : memref<64xi32>, memref<64xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async args(%sn=%ln) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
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
        %pa1 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%pa1] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %sel = arith.index_cast %hn : i32 to index
          %w = scf.index_switch %sel -> !air.async.token
          case 0 {
            %c0_2 = arith.constant 0 : index
            %c1_2 = arith.constant 1 : index
            %c2_2 = arith.constant 2 : index
            %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %r = scf.for %i = %c0_2 to %c2_2 step %c1_2 iter_args(%tk = %u0) -> (!air.async.token) {
              %9 = air.channel.get async [%tk] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
              %u2 = air.execute [%9, %u1] {
                func.call @kernel(%p, %q, %hn) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) -> ()
              }
              scf.yield %u2 : !air.async.token
            }
            %d = air.execute [%r] {
              memref.dealloc %p : memref<64xi32, 2 : i32>
            }
            scf.yield %d : !air.async.token
          }
          default {
            %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
            %u2 = air.execute [%9, %u1] {
              func.call @kernel2(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
            }
            %d0 = air.execute [%u2] {
              memref.dealloc %p : memref<64xi32, 2 : i32>
            }
            %u3, %p2 = air.execute [%d0] -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %11 = air.channel.get async [%u3] @ToCore[%tx, %ty] (%p2[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
            %u4 = air.execute [%11] {
              func.call @kernel2(%p2, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
            }
            %d1 = air.execute [%u4] {
              memref.dealloc %p2 : memref<64xi32, 2 : i32>
            }
            scf.yield %d1 : !air.async.token
          }
          %10 = air.channel.put async [%w] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
