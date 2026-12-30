// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A launch whose loop runs a run-time number of trips, %n, each feeding 64
// elements through a memtile to a core that adds one and draining them back;
// the segment and the herd loop %n times too. The launch's loop is the
// sequence's own: per trip, its tasks at that trip's offsets, all awaited
// before the next trip.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.runtime_sequence @f(
// CHECK: %[[N:.*]] = arith.index_cast %arg2 : i32 to index
// CHECK: scf.for %[[I:.*]] = %{{.*}} to %[[N]] step
// CHECK: arith.muli %[[I]], %c64
// CHECK: %[[A:.*]] = aiex.dma_configure_task_for @air_In_0 {
// CHECK: aie.dma_bd(%arg0 : memref<1024xi32> offset = %{{.*}} len = 64
// CHECK: aiex.dma_start_task(%[[A]])
// CHECK: arith.muli %[[I]], %c64
// CHECK: %[[B:.*]] = aiex.dma_configure_task_for @air_Out_0 {
// CHECK: aie.dma_bd(%arg1 : memref<1024xi32> offset = %{{.*}} len = 64
// CHECK: aiex.dma_start_task(%[[B]])
// CHECK-NEXT: aiex.dma_await_task(%[[A]])
// CHECK-NEXT: aiex.dma_free_task(%[[A]])
// CHECK-NEXT: aiex.dma_await_task(%[[B]])
// CHECK-NEXT: aiex.dma_free_task(%[[B]])
// CHECK-NEXT: }
module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func @f(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>, %n: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %ln=%n) : memref<1024xi32>, memref<1024xi32>, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %nn = arith.index_cast %ln : i32 to index
      %t0 = air.wait_all async
      %r = scf.for %i = %c0 to %nn step %c1_l iter_args(%t = %t0) -> (!air.async.token) {
        %off = arith.muli %i, %c64 : index
        %p = air.channel.put async [%t] @In[%c0] (%x[%off] [%c64] [%c1_l]) {id = 1 : i32} : (memref<1024xi32>)
        %g = air.channel.get async [%t] @Out[%c0] (%y[%off] [%c64] [%c1_l]) {id = 2 : i32} : (memref<1024xi32>)
        %j = air.wait_all async [%p, %g]
        scf.yield %j : !air.async.token
      }
      %2 = air.segment @seg async args(%sn=%ln) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %snn = arith.index_cast %sn : i32 to index
        %t1, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t2, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %s0 = air.wait_all async [%t1, %t2]
        %sr = scf.for %i = %c0_0 to %snn step %c1_0 iter_args(%st = %s0) -> (!air.async.token) {
          %3 = air.channel.get async [%st] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
          %4 = air.channel.put async [%3] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %5 = air.channel.get async [%st] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %6 = air.channel.put async [%5] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %w = air.wait_all async [%4, %6]
          scf.yield %w : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c64_h = arith.constant 64 : index
          %c1_i = arith.constant 1 : i32
          %hnn = arith.index_cast %hn : i32 to index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %h0 = air.wait_all async [%u0, %u1]
          %hr = scf.for %i = %c0_h to %hnn step %c1_h iter_args(%ht = %h0) -> (!air.async.token) {
            %7 = air.channel.get async [%ht] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
            %u2 = air.execute [%7] {
              scf.for %k = %c0_h to %c64_h step %c1_h {
                %v = memref.load %p[%k] : memref<64xi32, 2 : i32>
                %v1 = arith.addi %v, %c1_i : i32
                memref.store %v1, %q[%k] : memref<64xi32, 2 : i32>
              }
            }
            %8 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %8 : !air.async.token
          }
        }
      }
    }
    return
  }
}
