// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two cores run the same loop: it goes into one function both call, as
// air-to-aie's cores do. A core that runs such a function more than once
// calls it out of line, so that its frame is not part of the core's (a
// larger core frame can overflow the core's stack).

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-COUNT-2: func.call @__air_core_compute_shared_0(
// CHECK: func.func private @__air_core_compute_shared_0(
// CHECK-SAME: llvm.linkage = #llvm.linkage<internal>
// CHECK: scf.for

module {
  air.channel @In [2]
  air.channel @ToCore [2, 1]
  air.channel @FromCore [2, 1]
  air.channel @Out [2]
  func.func @f(%arg0: memref<128xi32>, %arg1: memref<128xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<128xi32>, memref<128xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %p0 = air.channel.put async @In[%c0] (%x[0] [64] [1]) {id = 2 : i32} : (memref<128xi32>)
      %p1 = air.channel.put async @In[%c1_0] (%x[64] [64] [1]) {id = 3 : i32} : (memref<128xi32>)
      %g0 = air.channel.get async @Out[%c0] (%y[0] [64] [1]) {id = 4 : i32} : (memref<128xi32>)
      %g1 = air.channel.get async @Out[%c1_0] (%y[64] [64] [1]) {id = 5 : i32} : (memref<128xi32>)
      %s = air.segment @seg async attributes {id = 6 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_1 = arith.constant 0 : index
        %c1_1 = arith.constant 1 : index
        %c2_1 = arith.constant 2 : index
        %t0_0, %a0 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1_0, %b0 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %r1_0 = air.channel.get async [%t0_0] @In[%c0_1] (%a0[] [] []) {id = 20 : i32} : (memref<64xi32, 1 : i32>)
        %r2_0 = air.channel.put async [%r1_0] @ToCore[%c0_1, %c0_1] (%a0[] [] []) {id = 21 : i32} : (memref<64xi32, 1 : i32>)
        %r3_0 = air.channel.get async [%t1_0] @FromCore[%c0_1, %c0_1] (%b0[] [] []) {id = 22 : i32} : (memref<64xi32, 1 : i32>)
        %r4_0 = air.channel.put async [%r3_0] @Out[%c0_1] (%b0[] [] []) {id = 23 : i32} : (memref<64xi32, 1 : i32>)
        %t0_1, %a1 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1_1, %b1 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %r1_1 = air.channel.get async [%t0_1] @In[%c1_1] (%a1[] [] []) {id = 24 : i32} : (memref<64xi32, 1 : i32>)
        %r2_1 = air.channel.put async [%r1_1] @ToCore[%c1_1, %c0_1] (%a1[] [] []) {id = 25 : i32} : (memref<64xi32, 1 : i32>)
        %r3_1 = air.channel.get async [%t1_1] @FromCore[%c1_1, %c0_1] (%b1[] [] []) {id = 26 : i32} : (memref<64xi32, 1 : i32>)
        %r4_1 = air.channel.put async [%r3_1] @Out[%c1_1] (%b1[] [] []) {id = 27 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c2_1, %sy=%c1_1) attributes {id = 11 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_2 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c3_i32 = arith.constant 3 : i32
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %5 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 12 : i32} : (memref<64xi32, 2 : i32>)
          %6 = air.execute [%5, %u1] {
            scf.for %i = %c0_2 to %c64 step %c1_2 {
              %v = memref.load %p[%i] : memref<64xi32, 2 : i32>
              %w = arith.muli %v, %c3_i32 : i32
              memref.store %w, %q[%i] : memref<64xi32, 2 : i32>
            }
          }
          %7 = air.channel.put async [%6] @FromCore[%tx, %ty] (%q[] [] []) {id = 13 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
