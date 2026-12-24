// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A line buffer: four core slots, two filled before a loop and one refilled
// each turn, the slot picked by the loop index under branches; each turn
// reads several slots. The DMA fills the slots in turn and runs at most one
// fill ahead of the core (its free lock counts one), and the core frees a
// slot's credit as it takes each fill: the slot the DMA fills next is the
// one the core read longest ago.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: %[[FREE:.*]] = aie.lock(%{{.*}}tile_0_2, {{[0-9]+}}) {init = 1 : i32}
// CHECK: %[[FULL:.*]] = aie.lock(%{{.*}}tile_0_2, {{[0-9]+}}) {init = 0 : i32}
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0, ^[[B0:bb[0-9]+]],
// CHECK: aie.dma_bd(%[[S0:[a-z0-9_]+]] :
// CHECK: aie.dma_bd(%[[S1:[a-z0-9_]+]] :
// CHECK: aie.dma_bd(%[[S2:[a-z0-9_]+]] :
// CHECK: aie.dma_bd(%[[S3:[a-z0-9_]+]] :
// CHECK: aie.next_bd ^[[B0]]
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[FREE]], Release
// CHECK: scf.for
// CHECK: scf.if
// CHECK: aie.use_lock(%[[FULL]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[FREE]], Release

module {
  air.channel @In [1]
  air.channel @Rows [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, index) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<512xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<512xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %p = air.channel.put async @In[%c0] (%x[] [] []) {id = 2 : i32} : (memref<512xi32>)
      %s = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c8_0 = arith.constant 8 : index
        %c64_0 = arith.constant 64 : index
        %t0, %a = air.execute -> (memref<512xi32, 1 : i32>) {
          %m = memref.alloc() : memref<512xi32, 1 : i32>
          air.execute_terminator %m : memref<512xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<512xi32, 1 : i32>)
        %l = scf.for %i = %c0_0 to %c8_0 step %c1_0 iter_args(%tk = %g) -> (!air.async.token) {
          %o = arith.muli %i, %c64_0 : index
          %pp = air.channel.put async [%tk] @Rows[%c0_0, %c0_0] (%a[%o] [64] [1]) {id = 5 : i32} : (memref<512xi32, 1 : i32>)
          scf.yield %pp : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 6 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c2_1 = arith.constant 2 : index
          %c3_1 = arith.constant 3 : index
          %c4_1 = arith.constant 4 : index
          %c6_1 = arith.constant 6 : index
          %c8_1 = arith.constant 8 : index
          %u0, %b0 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %b1 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u2, %b2 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u3, %b3 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %g0 = air.channel.get async [%u0] @Rows[%tx, %ty] (%b0[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %g1 = air.channel.get async [%u1, %g0] @Rows[%tx, %ty] (%b1[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
          %r = scf.for %i = %c0_1 to %c8_1 step %c1_1 iter_args(%tk = %g1) -> (!air.async.token) {
            %n = arith.addi %i, %c1_1 : index
            %lo = arith.cmpi sge, %i, %c1_1 : index
            %hi = arith.cmpi sle, %i, %c6_1 : index
            %in = arith.andi %lo, %hi : i1
            %w = scf.if %in -> (!air.async.token) {
              %slot = arith.remui %n, %c4_1 : index
              %e0 = arith.cmpi eq, %slot, %c0_1 : index
              %x0 = scf.if %e0 -> (!air.async.token) {
                %q = air.channel.get async [%tk] @Rows[%tx, %ty] (%b0[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
                scf.yield %q : !air.async.token
              } else {
                scf.yield %tk : !air.async.token
              }
              %e1 = arith.cmpi eq, %slot, %c1_1 : index
              %x1 = scf.if %e1 -> (!air.async.token) {
                %q = air.channel.get async [%x0] @Rows[%tx, %ty] (%b1[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
                scf.yield %q : !air.async.token
              } else {
                scf.yield %x0 : !air.async.token
              }
              %e2 = arith.cmpi eq, %slot, %c2_1 : index
              %x2 = scf.if %e2 -> (!air.async.token) {
                %q = air.channel.get async [%x1] @Rows[%tx, %ty] (%b2[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
                scf.yield %q : !air.async.token
              } else {
                scf.yield %x1 : !air.async.token
              }
              %e3 = arith.cmpi eq, %slot, %c3_1 : index
              %x3 = scf.if %e3 -> (!air.async.token) {
                %q = air.channel.get async [%x2] @Rows[%tx, %ty] (%b3[] [] []) {id = 12 : i32} : (memref<64xi32, 2 : i32>)
                scf.yield %q : !air.async.token
              } else {
                scf.yield %x2 : !air.async.token
              }
              scf.yield %x3 : !air.async.token
            } else {
              scf.yield %tk : !air.async.token
            }
            %k = air.execute [%w] {
              func.call @kernel(%b0, %b1, %b2, %b3, %i) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, index) -> ()
            }
            scf.yield %k : !air.async.token
          }
        }
      }
    }
    return
  }
}
