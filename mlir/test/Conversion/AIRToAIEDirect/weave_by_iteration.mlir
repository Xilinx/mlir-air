// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Three launch iterations, each receiving two transfers on one channel and one
// on another. The channels take turns within an iteration and go on to the
// next together, as air-to-aie's sequence loop issues them: turns across
// iterations would run the channel of one transfer an iteration ahead of the
// other.

// CHECK: aie.runtime_sequence @f
// CHECK: aiex.dma_configure_task_for @air_Out0
// CHECK-NEXT: aie.dma_bd(%arg0 : memref<768xi32> offset = 128 len = 64
// CHECK: aiex.dma_configure_task_for @air_Out1
// CHECK-NEXT: aie.dma_bd(%arg1 : memref<384xi32> offset = 0 len = 64
// CHECK: aiex.dma_configure_task_for @air_Out0
// CHECK-NEXT: aie.dma_bd(%arg0 : memref<768xi32> offset = 0 len = 64
// CHECK: aiex.dma_configure_task_for @air_Out0
// CHECK-NEXT: aie.dma_bd(%arg0 : memref<768xi32> offset = 640 len = 64
// CHECK: aiex.dma_configure_task_for @air_Out1
// CHECK-NEXT: aie.dma_bd(%arg1 : memref<384xi32> offset = 256 len = 64

module {
  air.channel @Out0 [1, 1]
  air.channel @Out1 [1, 1]
  func.func @f(%arg0: memref<768xi32>, %arg1: memref<384xi32>) {
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c3, %l3=%c1) args(%y0=%arg0, %y1=%arg1) : memref<768xi32>, memref<384xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c2_l = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c256 = arith.constant 256 : index
      // (the launch's blocks in the order 0, 2, 1: no transfer folds
      // across its iterations)
      %first = arith.cmpi eq, %l0, %c0 : index
      %second = arith.cmpi eq, %l0, %c1_l : index
      %k1 = arith.select %second, %c2_l, %c1_l : index
      %k = arith.select %first, %c0, %k1 : index
      %b0 = arith.muli %k, %c256 : index
      %o00 = arith.addi %b0, %c128 : index
      air.channel.get @Out0[%c0, %c0] (%y0[%o00] [%c64] [%c1_l]) {id = 10 : i32} : (memref<768xi32>)
      air.channel.get @Out0[%c0, %c0] (%y0[%b0] [%c64] [%c1_l]) {id = 11 : i32} : (memref<768xi32>)
      %b1 = arith.muli %k, %c128 : index
      air.channel.get @Out1[%c0, %c0] (%y1[%b1] [%c64] [%c1_l]) {id = 20 : i32} : (memref<384xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %h0 = air.herd @h0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          scf.for %j = %c0_h to %c2_h step %c1_h {
            air.channel.put @Out0[%tx, %ty] (%q[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 4 : i32, x_loc = 1 : i64, y_loc = 2 : i64} {
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          air.channel.put @Out1[%tx, %ty] (%q[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
