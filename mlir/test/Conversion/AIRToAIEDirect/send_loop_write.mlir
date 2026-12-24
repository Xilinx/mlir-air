// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// The core writes a slot once and sends it from inside a loop, three
// times. It takes the slot before the write (its last run's sends done),
// gives it back at the loop, and each send in the loop takes it again
// before it hands it to the DMA.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: %[[FREE:.*]] = aie.lock(%{{.*}}tile_0_2, 0) {init = 1 : i32}
// CHECK: %[[FULL:.*]] = aie.lock(%{{.*}}tile_0_2, 1) {init = 0 : i32}
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[FREE]], AcquireGreaterEqual
// CHECK: scf.for
// CHECK: memref.store
// CHECK: aie.use_lock(%[[FREE]], Release
// CHECK: scf.for
// CHECK: aie.use_lock(%[[FREE]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[FULL]], Release

module {
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func @f(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %g0 = air.channel.get async @Out[%c0] (%y[0] [64] [1]) {id = 1 : i32} : (memref<192xi32>)
      %g1 = air.channel.get async [%g0] @Out[%c0] (%y[64] [64] [1]) {id = 2 : i32} : (memref<192xi32>)
      %g2 = air.channel.get async [%g1] @Out[%c0] (%y[128] [64] [1]) {id = 3 : i32} : (memref<192xi32>)
      %3 = air.segment @seg async attributes {id = 4 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c3_0 = arith.constant 3 : index
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %l = scf.for %i = %c0_0 to %c3_0 step %c1_0 iter_args(%tk = %t1) -> (!air.async.token) {
          %6 = air.channel.get async [%tk] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %7 : !air.async.token
        }
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 7 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c3_1 = arith.constant 3 : index
          %c64 = arith.constant 64 : index
          %c7_i32 = arith.constant 7 : i32
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %w = air.execute [%u1] {
            scf.for %i = %c0_1 to %c64 step %c1_1 {
              memref.store %c7_i32, %q[%i] : memref<64xi32, 2 : i32>
            }
          }
          %s = scf.for %i = %c0_1 to %c3_1 step %c1_1 iter_args(%tk = %w) -> (!air.async.token) {
            %9 = air.channel.put async [%tk] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %9 : !air.async.token
          }
          %d = air.execute [%s] {
            memref.dealloc %q : memref<64xi32, 2 : i32>
          }
        }
      }
    }
    return
  }
}
