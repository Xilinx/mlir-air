// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Six receives on each of two channels, the program taking all of the first
// channel's before the second's, from two cores that make them in step. A
// channel queues four tasks: in program order the sequence would wait on the
// first channel's fifth and sixth while the second's queue ran dry. The
// channels take turns instead, as air-to-aie weaves them: a task each, and
// then a wait each.

// CHECK: aie.runtime_sequence @f
// CHECK: %[[A0:.*]] = aiex.dma_configure_task_for @air_Out0
// CHECK-NOT: aiex.dma_configure_task_for @air_Out0
// CHECK: %[[B0:.*]] = aiex.dma_configure_task_for @air_Out1
// CHECK: aiex.dma_await_task(%[[A0]])
// CHECK: aiex.dma_configure_task_for @air_Out0
// CHECK-NOT: aiex.dma_configure_task_for @air_Out0
// CHECK: aiex.dma_await_task(%[[B0]])
// CHECK: aiex.dma_configure_task_for @air_Out1

module {
  air.channel @Out0 [1, 1]
  air.channel @Out1 [1, 1]
  func.func @f(%arg0: memref<384xi32>, %arg1: memref<384xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y0=%arg0, %y1=%arg1) : memref<384xi32>, memref<384xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c6 = arith.constant 6 : index
      %c64 = arith.constant 64 : index
      %oOut00 = arith.constant 0 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut00] [%c64] [%c1_l]) {id = 10 : i32} : (memref<384xi32>)
      %oOut01 = arith.constant 128 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut01] [%c64] [%c1_l]) {id = 11 : i32} : (memref<384xi32>)
      %oOut02 = arith.constant 64 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut02] [%c64] [%c1_l]) {id = 12 : i32} : (memref<384xi32>)
      %oOut03 = arith.constant 256 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut03] [%c64] [%c1_l]) {id = 13 : i32} : (memref<384xi32>)
      %oOut04 = arith.constant 192 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut04] [%c64] [%c1_l]) {id = 14 : i32} : (memref<384xi32>)
      %oOut05 = arith.constant 320 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%oOut05] [%c64] [%c1_l]) {id = 15 : i32} : (memref<384xi32>)
      %oOut10 = arith.constant 0 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut10] [%c64] [%c1_l]) {id = 20 : i32} : (memref<384xi32>)
      %oOut11 = arith.constant 128 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut11] [%c64] [%c1_l]) {id = 21 : i32} : (memref<384xi32>)
      %oOut12 = arith.constant 64 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut12] [%c64] [%c1_l]) {id = 22 : i32} : (memref<384xi32>)
      %oOut13 = arith.constant 256 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut13] [%c64] [%c1_l]) {id = 23 : i32} : (memref<384xi32>)
      %oOut14 = arith.constant 192 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut14] [%c64] [%c1_l]) {id = 24 : i32} : (memref<384xi32>)
      %oOut15 = arith.constant 320 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%oOut15] [%c64] [%c1_l]) {id = 25 : i32} : (memref<384xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %h0 = air.herd @h0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c6_h = arith.constant 6 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          scf.for %j = %c0_h to %c6_h step %c1_h {
            air.channel.put @Out0[%tx, %ty] (%q[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 4 : i32, x_loc = 1 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c6_h = arith.constant 6 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          scf.for %j = %c0_h to %c6_h step %c1_h {
            air.channel.put @Out1[%tx, %ty] (%q[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
