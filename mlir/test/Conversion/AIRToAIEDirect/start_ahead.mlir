// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Five sends on one channel, then the receive of the results. The fifth send
// waits for a free slot in the channel's queue, and that needs the cores to
// make progress, which needs the receive: the receive starts first (the
// channels taking turns, it goes right after the first send).

// CHECK: aie.runtime_sequence @f
// CHECK: %[[IN0:.*]] = aiex.dma_configure_task_for @air_In_0
// CHECK: %[[OUT:.*]] = aiex.dma_configure_task_for @air_Out_0
// CHECK: aiex.dma_start_task(%[[OUT]])
// CHECK-COUNT-3: aiex.dma_configure_task_for @air_In_0
// CHECK: aiex.dma_await_task(%[[IN0]])
// CHECK: aiex.dma_configure_task_for @air_In_0

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%a0: memref<64xi32>, %a1: memref<64xi32>, %a2: memref<64xi32>, %a3: memref<64xi32>, %a4: memref<64xi32>, %arg5: memref<320xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x0=%a0, %x1=%a1, %x2=%a2, %x3=%a3, %x4=%a4, %y=%arg5) : memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<320xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %p0 = air.channel.put async @In[%c0] (%x0[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %p1 = air.channel.put async [%p0] @In[%c0] (%x1[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %p2 = air.channel.put async [%p1] @In[%c0] (%x2[] [] []) {id = 3 : i32} : (memref<64xi32>)
      %p3 = air.channel.put async [%p2] @In[%c0] (%x3[] [] []) {id = 4 : i32} : (memref<64xi32>)
      %p4 = air.channel.put async [%p3] @In[%c0] (%x4[] [] []) {id = 5 : i32} : (memref<64xi32>)
      %g = air.channel.get async @Out[%c0] (%y[] [] []) {id = 6 : i32} : (memref<320xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c5 = arith.constant 5 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %l = scf.for %i = %c0_0 to %c5 step %c1_0 iter_args(%tk = %t0) -> (!air.async.token) {
          %4 = air.channel.get async [%tk] @In[%c0_0] (%a[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
          %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 8 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %5 : !air.async.token
        }
        %lo = scf.for %i = %c0_0 to %c5 step %c1_0 iter_args(%tk = %t1) -> (!air.async.token) {
          %6 = air.channel.get async [%tk] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 9 : i32} : (memref<64xi32, 1 : i32>)
          %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %7 : !air.async.token
        }
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c5_1 = arith.constant 5 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %h = scf.for %i = %c0_1 to %c5_1 step %c1_1 iter_args(%tk = %u0) -> (!air.async.token) {
            %9 = air.channel.get async [%tk, %u1] @ToCore[%tx, %ty] (%p[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
            %u2 = air.execute [%9] {
              func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
            }
            %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 12 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %10 : !air.async.token
          }
        }
      }
    }
    return
  }
}
