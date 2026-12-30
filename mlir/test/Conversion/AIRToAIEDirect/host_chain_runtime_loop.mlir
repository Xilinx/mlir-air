// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer on a host chain (air.host_chain): filled and sent three
// times, then a run-time number of trips filling it and sending it four times,
// then filled and sent once. The sequence writes and starts the chain's tasks,
// each BD as long as its issue says: the fills before, in and after the loop,
// the loop's run as often as the loop runs, each fill taking the sends of the
// one before it. The loop's trips are all its second (taking four); its first
// takes one more than the three sent before it, which the first fill leaves
// by taking nothing (an equal acquire of the lock's initial value). The sends,
// all alike, are one task run 3 + 4 n + 1 times. All are awaited at the end.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.runtime_sequence @f(
// CHECK: %[[F0:.*]] = aiex.dma_configure_task(%[[MT:.*]], S2MM, 0) {
// CHECK: aie.use_lock(%[[P:.*]], Acquire, %c1_i32{{.*}})
// CHECK: aie.dma_bd(%[[BUF:.*]] : memref<64xi32, 1 : i32> offset = 0 len = %{{.*}})
// CHECK: aie.use_lock(%[[C:.*]], Release, %c3_i32{{.*}})
// CHECK: aiex.dma_start_task(%[[F0]])
// CHECK: %[[F1:.*]] = aiex.dma_configure_task(%[[MT]], S2MM, 0) repeat %{{.*}} : i32 {
// CHECK: aie.use_lock(%[[P]], AcquireGreaterEqual, %c4_i32{{.*}})
// CHECK: aie.dma_bd(%[[BUF]]
// CHECK: aie.use_lock(%[[C]], Release, %c4_i32{{.*}})
// CHECK: aiex.dma_start_task(%[[F1]])
// CHECK: %[[F2:.*]] = aiex.dma_configure_task(%[[MT]], S2MM, 0) {
// CHECK: aie.use_lock(%[[P]], AcquireGreaterEqual, %c4_i32{{.*}})
// CHECK: aie.dma_bd(%[[BUF]]
// CHECK: aie.use_lock(%[[C]], Release, %c1_i32{{.*}})
// CHECK: aiex.dma_start_task(%[[F2]])
// CHECK: %[[N4:.*]] = arith.muli %{{.*}}, %c4{{.*}} : index
// CHECK: %[[R:.*]] = arith.addi %c4{{.*}}, %[[N4]] : index
// CHECK: %[[R1:.*]] = arith.subi %[[R]], %c1{{.*}} : index
// CHECK: %[[RV:.*]] = arith.index_cast %[[R1]] : index to i32
// CHECK: %[[S:.*]] = aiex.dma_configure_task(%[[MT]], MM2S, {{[0-9]}}) repeat %[[RV]] : i32 {
// CHECK: aie.use_lock(%[[C]], AcquireGreaterEqual, %c1_i32{{.*}})
// CHECK: aie.dma_bd(%[[BUF]]
// CHECK: aie.use_lock(%[[P]], Release, %c1_i32{{.*}})
// CHECK: aie.end
// CHECK: aiex.dma_start_task(%[[S]])
// CHECK-NOT: aiex.dma_configure_task(
// CHECK: aiex.dma_configure_task_for @air_In_0
// CHECK: aiex.dma_await_task(%[[F0]])
// CHECK-NEXT: aiex.dma_await_task(%[[F1]])
// CHECK-NEXT: aiex.dma_await_task(%[[F2]])
// CHECK-NEXT: aiex.dma_await_task(%[[S]])

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  func.func @f(%arg0: memref<4096xi32>, %n: i32, %len: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %ln=%n, %ll=%len) : memref<4096xi32>, i32, i32 attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %nn = arith.index_cast %ln : i32 to index
      %trips = arith.addi %nn, %c2 : index
      %elems = arith.muli %trips, %c64 : index
      %p = air.channel.put async @In[%c0] (%x[%c0] [%elems] [%c1_l]) {id = 1 : i32} : (memref<4096xi32>)
      %2 = air.segment @seg async args(%sn=%ln, %sl=%ll) : i32, i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        %snn = arith.index_cast %sn : i32 to index
        %sll = arith.index_cast %sl : i32 to index
        %snn4 = arith.muli %snn, %c4_0 : index
        %t1, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        air.channel.issue @In[%c0_0] length(%sll) {air.host_chain, air.length_bound = 64 : i64, issue_id = 1 : i64}
        %3 = air.channel.get async [%t1] @In[%c0_0] (%a[] [] []) {air.host_chain = 1 : i64, id = 2 : i32} : (memref<64xi32, 1 : i32>)
        air.channel.issue @ToCore[%c0_0, %c0_0] length(%sll) {air.host_chain, air.length_bound = 64 : i64, issue_id = 2 : i64}
        %4 = air.channel.put async [%3] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 2 : i64, id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 2 : i64, id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.put async [%5] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 2 : i64, id = 5 : i32} : (memref<64xi32, 1 : i32>)
        air.channel.issue @In[%c0_0] length(%sll) count(%snn) {air.host_chain, air.length_bound = 64 : i64, issue_id = 3 : i64}
        air.channel.issue @ToCore[%c0_0, %c0_0] length(%sll) count(%snn4) {air.host_chain, air.length_bound = 64 : i64, issue_id = 4 : i64}
        %7 = scf.for %i = %c0_0 to %snn step %c1_0 iter_args(%st = %6) -> (!air.async.token) {
          %8 = air.channel.get async [%st] @In[%c0_0] (%a[] [] []) {air.host_chain = 3 : i64, id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %9 = air.channel.put async [%8] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 4 : i64, id = 7 : i32} : (memref<64xi32, 1 : i32>)
          %10 = air.channel.put async [%9] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 4 : i64, id = 8 : i32} : (memref<64xi32, 1 : i32>)
          %11 = air.channel.put async [%10] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 4 : i64, id = 9 : i32} : (memref<64xi32, 1 : i32>)
          %12 = air.channel.put async [%11] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 4 : i64, id = 10 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %12 : !air.async.token
        }
        air.channel.issue @In[%c0_0] length(%sll) {air.host_chain, air.length_bound = 64 : i64, issue_id = 5 : i64}
        %13 = air.channel.get async [%7] @In[%c0_0] (%a[] [] []) {air.host_chain = 5 : i64, id = 11 : i32} : (memref<64xi32, 1 : i32>)
        air.channel.issue @ToCore[%c0_0, %c0_0] length(%sll) {air.host_chain, air.length_bound = 64 : i64, issue_id = 6 : i64}
        %14 = air.channel.put async [%13] @ToCore[%c0_0, %c0_0] (%a[] [] []) {air.host_chain = 6 : i64, id = 12 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c4_h = arith.constant 4 : index
          %c4b = arith.constant 4 : index
          %hnn = arith.index_cast %hn : i32 to index
          %hm = arith.muli %hnn, %c4_h : index
          %ht = arith.addi %hm, %c4b : index
          %u0, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %hr = scf.for %i = %c0_h to %ht step %c1_h iter_args(%tt = %u0) -> (!air.async.token) {
            %15 = air.channel.get async [%tt] @ToCore[%tx, %ty] (%q[] [] []) {id = 13 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %15 : !air.async.token
          }
        }
      }
    }
    return
  }
}
