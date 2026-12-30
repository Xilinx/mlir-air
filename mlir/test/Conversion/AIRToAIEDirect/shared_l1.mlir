// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// An L1 buffer two herds share, passed to each as an operand: one buffer on
// a tile both cores reach, its writer and reader ordered by a lock pair.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l10_cons_lock"}
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%{{.*}}, {{[0-9]+}}) {init = 1 : i32, sym_name = "shared_l10_prod_lock"}
// CHECK-DAG: %[[BUF:.*]] = aie.buffer(%{{.*}}) {sym_name = "shared_l10"} : memref<16xi32, 2 : i32>
// CHECK: aie.core(%{{.*}}tile_0_2)
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual
// CHECK: memref.store %{{.*}}, %[[BUF]]
// CHECK: aie.use_lock(%[[CONS]], Release
// CHECK: aie.core(%{{.*}}tile_0_3)
// CHECK: aie.use_lock(%[[CONS]], AcquireGreaterEqual
// CHECK: memref.load %[[BUF]]
// CHECK: aie.use_lock(%[[PROD]], Release

module {
  air.channel @Out [1]
  air.channel @FromCore [1, 1]
  func.func @f(%arg0: memref<16xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<16xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 1 : i32} : (memref<16xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %b = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %ts, %s = air.execute -> (memref<16xi32, 2 : i32>) {
          %m = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %m : memref<16xi32, 2 : i32>
        }
        %3 = air.channel.get async [%t0] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 2 : i32} : (memref<16xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @Out[%c0_0] (%b[] [] []) {id = 3 : i32} : (memref<16xi32, 1 : i32>)
        %5 = air.herd @w async [%ts] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hs=%s) : memref<16xi32, 2 : i32> attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c7 = arith.constant 7 : i32
          memref.store %c7, %hs[%c0_1] : memref<16xi32, 2 : i32>
        }
        %6 = air.herd @r async [%5] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hs=%s) : memref<16xi32, 2 : i32> attributes {id = 4 : i32, x_loc = 0 : i64, y_loc = 3 : i64} {
          %c0_1 = arith.constant 0 : index
          %u0, %q = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %v = memref.load %hs[%c0_1] : memref<16xi32, 2 : i32>
          memref.store %v, %q[%c0_1] : memref<16xi32, 2 : i32>
          %7 = air.channel.put async [%u0] @FromCore[%tx, %ty] (%q[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
