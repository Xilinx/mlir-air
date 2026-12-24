// RUN: air-opt %s -air-to-aie-direct='device=npu2' -o /dev/null 2>&1 | FileCheck %s

// A loop's iterations lower to one device; a warning lowering it gives is
// given once, not once per iteration.

// CHECK-COUNT-1: warning: shared L1 buffer has write-only access pattern
// CHECK-NOT: warning:

module {
  air.channel @Out [1]
  air.channel @FromCore [1, 1]
  func.func @f(%arg0: memref<16xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %t = air.wait_all async
    %r = scf.for %i = %c0 to %c3 step %c1 iter_args(%d = %t) -> (!air.async.token) {
      %0 = air.launch async [%d] (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<16xi32> attributes {id = 1 : i32} {
        %c0_2 = arith.constant 0 : index
        %1 = air.channel.get async @Out[%c0_2] (%y[] [] []) {id = 1 : i32} : (memref<16xi32>)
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
            %c8 = arith.constant 8 : i32
            %u0, %q = air.execute -> (memref<16xi32, 2 : i32>) {
              %m = memref.alloc() : memref<16xi32, 2 : i32>
              air.execute_terminator %m : memref<16xi32, 2 : i32>
            }
            memref.store %c8, %hs[%c0_1] : memref<16xi32, 2 : i32>
            memref.store %c8, %q[%c0_1] : memref<16xi32, 2 : i32>
            %7 = air.channel.put async [%u0] @FromCore[%tx, %ty] (%q[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
          }
        }
      }
      scf.yield %0 : !air.async.token
    }
    return
  }
}
