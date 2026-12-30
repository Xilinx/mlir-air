// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A branch on the parity of a loop index, each block receiving into its own
// buffer: the blocks take turns, which unrolling the loop shows, so the DMA
// serves them in turn, a lock pair per buffer.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]],
// CHECK: aie.dma_bd(%[[P:[a-z0-9_]+]] : memref<64xi32, 2 : i32>
// CHECK: aie.dma_bd(%[[Q:[a-z0-9_]+]] : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd ^[[B0]]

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
        %c4_0 = arith.constant 4 : index
        %5 = scf.for %i = %c0_0 to %c4_0 step %c1_0 iter_args(%tk = %4) -> (!air.async.token) {
          %pp = air.channel.put async [%tk] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %pp : !air.async.token
        }
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %c0_2 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c2_2 = arith.constant 2 : index
          %c4_2 = arith.constant 4 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %w = scf.for %i = %c0_2 to %c4_2 step %c1_2 iter_args(%tk = %u0) -> (!air.async.token) {
            %par = arith.remui %i, %c2_2 : index
            %even = arith.cmpi eq, %par, %c0_2 : index
            %xx = scf.if %even -> (!air.async.token) {
              %9 = air.channel.get async [%tk] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
              %k = air.execute [%9] {
                func.call @kernel2(%p, %p) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
              }
              scf.yield %k : !air.async.token
            } else {
              %9 = air.channel.get async [%tk] @ToCore[%tx, %ty] (%q[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
              %k = air.execute [%9] {
                func.call @kernel2(%q, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
              }
              scf.yield %k : !air.async.token
            }
            scf.yield %xx : !air.async.token
          }
          %10 = air.channel.put async [%w] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
