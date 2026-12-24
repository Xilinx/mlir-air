// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A branch on data: one block sends on what it receives (two buffers in
// turn), the other sends a buffer it computes. As air-to-aie does, the first
// block's sends copy into a buffer of their own and send that, so that the
// sending channel has one buffer in both blocks, which its DMA needs: it
// does not know which block runs.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.mem(
// CHECK: aie.dma_start(MM2S, 0, ^bb[[B:[0-9]+]],
// CHECK: ^bb[[B]]:
// CHECK: aie.dma_bd(%[[OUT:.*]] : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd ^bb[[B]]
// CHECK: aie.core
// CHECK: case 0 {
// CHECK: {{memory_space_cast|memref.store}}{{.*}}%[[OUT]]
// CHECK: default {
// CHECK: func.call @kernel2(%{{.*}}, %[[OUT]])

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
      %gy2 = air.channel.get async [%2] @Out[%c0] (%y[] [] []) {id = 23 : i32} : (memref<64xi32>)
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
        %5 = air.channel.put async [%pa1] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 20 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %g2 = air.channel.get async [%7] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 21 : i32} : (memref<64xi32, 1 : i32>)
        %p2 = air.channel.put async [%g2] @Out[%c0_0] (%b[] [] []) {id = 22 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %sel = arith.index_cast %hn : i32 to index
          scf.index_switch %sel
          case 0 {
            %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %u2, %r2 = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
            %10 = air.channel.put async [%9] @FromCore[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
            %11 = air.channel.get async [%u2] @ToCore[%tx, %ty] (%r2[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
            %12 = air.channel.put async [%11, %10] @FromCore[%tx, %ty] (%r2[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield
          }
          default {
            %uq, %qq = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
            %u3 = air.execute [%9, %uq] {
              func.call @kernel2(%p, %qq) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
            }
            %u4, %pp = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %13 = air.channel.get async [%u3, %u4] @ToCore[%tx, %ty] (%pp[] [] []) {id = 12 : i32} : (memref<64xi32, 2 : i32>)
            %u5 = air.execute [%13] {
              func.call @kernel2(%pp, %qq) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
            }
            %14 = air.channel.put async [%u5] @FromCore[%tx, %ty] (%qq[] [] []) {id = 13 : i32} : (memref<64xi32, 2 : i32>)
            %15 = air.channel.put async [%14] @FromCore[%tx, %ty] (%qq[] [] []) {id = 14 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield
          }
        }
      }
    }
    return
  }
}
