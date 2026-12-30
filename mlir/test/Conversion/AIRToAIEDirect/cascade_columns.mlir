// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A cascade subchannel a 2x2 herd's columns each use: in each column the
// upper core sends down to the lower one. The ends pair up by which cores
// are neighbours, one cascade per column.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: aie.cascade_flow(%{{.*}}tile_0_3, %{{.*}}tile_0_2)
// CHECK-DAG: aie.cascade_flow(%{{.*}}tile_1_3, %{{.*}}tile_1_2)

module {
  air.channel @Casc [1] {channel_type = "npu_cascade"}
  air.channel @Out [2, 1]
  air.channel @Y [2]
  func.func @f(%arg0: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<32xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %1 = air.channel.get async @Y[%c0] (%y[%c0] [%c16] [%c1_1]) {id = 1 : i32} : (memref<32xi32>)
      %2 = air.channel.get async @Y[%c1_1] (%y[%c16] [%c16] [%c1_1]) {id = 2 : i32} : (memref<32xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %ta, %a = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %tb, %bb = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %4 = air.channel.get async [%ta] @Out[%c0_0, %c0_0] (%a[] [] []) {id = 3 : i32} : (memref<16xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @Y[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<16xi32, 1 : i32>)
        %6 = air.channel.get async [%tb] @Out[%c1_0, %c0_0] (%bb[] [] []) {id = 5 : i32} : (memref<16xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Y[%c1_0] (%bb[] [] []) {id = 6 : i32} : (memref<16xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c2_0, %sy=%c2_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %t0, %b = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %top = arith.cmpi eq, %ty, %c0_h : index
          scf.if %top {
            %g = air.channel.get async [%t0] @Casc[%c0_h] (%b[] [] []) {id = 7 : i32} : (memref<16xi32, 2 : i32>)
            %p = air.channel.put async [%g] @Out[%tx, %c0_h] (%b[] [] []) {id = 8 : i32} : (memref<16xi32, 2 : i32>)
          } else {
            %c5 = arith.constant 5 : i32
            memref.store %c5, %b[%c0_h] : memref<16xi32, 2 : i32>
            %p = air.channel.put async [%t0] @Casc[%c0_h] (%b[] [] []) {id = 9 : i32} : (memref<16xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
