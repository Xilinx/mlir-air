// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A constant global the core reads: the device's own copy of it, read in
// the core's memory space, as air-to-aie's.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: memref.global "private" constant @tab_0 : memref<4xi32> = dense<[1, 2, 3, 4]> {air.copy_of = @tab}
// CHECK: aie.core(
// CHECK: %[[G:.*]] = memref.get_global @tab_0 : memref<4xi32>
// CHECK: %[[C:.*]] = memref.memory_space_cast %[[G]] : memref<4xi32> to memref<4xi32, 2 : i32>
// CHECK: memref.load %[[C]]

module {
  air.channel @Out [1]
  air.channel @FromCore [1, 1]
  memref.global "private" constant @tab : memref<4xi32, 2 : i32> = dense<[1, 2, 3, 4]>
  func.func @f(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<16xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 1 : i32} : (memref<16xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %t0, %b = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %3 = air.channel.get async [%t0] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 2 : i32} : (memref<16xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @Out[%c0_0] (%b[] [] []) {id = 3 : i32} : (memref<16xi32, 1 : i32>)
        %c1_0 = arith.constant 1 : index
        %6 = air.herd @r async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 4 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %u0, %q = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %g = memref.get_global @tab : memref<4xi32, 2 : i32>
          %v = memref.load %g[%c0_1] : memref<4xi32, 2 : i32>
          memref.store %v, %q[%c0_1] : memref<16xi32, 2 : i32>
          %7 = air.channel.put async [%u0] @FromCore[%tx, %ty] (%q[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
