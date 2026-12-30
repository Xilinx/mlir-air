// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A host transfer's offset with a floordiv of a loop's induction variable:
// i + (i floordiv 64) * 64 over i = 0, 64, ..., 448 is 2 * i at every point
// the loop takes, so the loop is a BD dim of stride 128.

// CHECK: aiex.dma_configure_task_for @air_XIn {
// CHECK-NEXT: aie.dma_bd(%{{.*}} : memref<1024xi32> offset = 0 len = 512 sizes = [8, 64] strides = [128, 1])

#map = affine_map<()[s0] -> (s0 + (s0 floordiv 64) * 64)>
module {
  air.channel @XIn []
  air.channel @YOut []
  func.func @f(%arg0: memref<1024xi32>, %arg1: memref<512xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<1024xi32>, memref<512xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c512 = arith.constant 512 : index
      %c1_1 = arith.constant 1 : index
      %t = air.wait_all async
      %1 = scf.for %i = %c0 to %c512 step %c64 iter_args(%tk = %t) -> (!air.async.token) {
        %o = affine.apply #map()[%i]
        %p = air.channel.put async [%tk] @XIn[] (%x[%o] [%c64] [%c1_1]) {id = 1 : i32} : (memref<1024xi32>)
        scf.yield %p : !air.async.token
      }
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %t0, %b = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c8_h = arith.constant 8 : index
          %lp = scf.for %j = %c0_h to %c8_h step %c1_h iter_args(%tk = %t0) -> (!air.async.token) {
            %5 = air.channel.get async [%tk] @XIn[] (%b[] [] []) {id = 2 : i32} : (memref<64xi32, 2 : i32>)
            %6 = air.channel.put async [%5] @YOut[] (%b[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %6 : !air.async.token
          }
        }
      }
      %3 = air.channel.get async @YOut[] (%y[] [] []) {id = 4 : i32} : (memref<512xi32>)
    }
    return
  }
}
