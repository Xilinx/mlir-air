// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// The core takes three slots in the order the DMA fills them (p, q, r) and
// frees q first. p and r it frees in turn, so they share a counting pair;
// q, freed out of turn, has a pair of its own.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[PR_FREE:.*]] = aie.lock(%{{.*}}tile_0_2, 0) {init = 2 : i32}
// CHECK-DAG: %[[PR_FULL:.*]] = aie.lock(%{{.*}}tile_0_2, 1) {init = 0 : i32}
// CHECK-DAG: %[[Q_FREE:.*]] = aie.lock(%{{.*}}tile_0_2, 2) {init = 1 : i32}
// CHECK-DAG: %[[Q_FULL:.*]] = aie.lock(%{{.*}}tile_0_2, 3) {init = 0 : i32}
// CHECK-NOT: aie.lock(%{{.*}}tile_0_2, 4)
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.use_lock(%[[PR_FREE]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[PR_FULL]], Release
// CHECK: aie.use_lock(%[[Q_FREE]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[Q_FULL]], Release
// CHECK: aie.use_lock(%[[PR_FREE]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[PR_FULL]], Release
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[PR_FULL]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[Q_FULL]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[PR_FULL]], AcquireGreaterEqual
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%[[Q_FREE]], Release
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%[[PR_FREE]], Release
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%[[PR_FREE]], Release

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 2 : i32} : (memref<192xi32>)
      %2 = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %a = air.execute -> (memref<192xi32, 1 : i32>) {
          %m = memref.alloc() : memref<192xi32, 1 : i32>
          air.execute_terminator %m : memref<192xi32, 1 : i32>
        }
        %3 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<192xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @ToCore[%c0_0, %c0_0] (%a[0] [64] [1]) {id = 5 : i32} : (memref<192xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[64] [64] [1]) {id = 6 : i32} : (memref<192xi32, 1 : i32>)
        %6 = air.channel.put async [%5] @ToCore[%c0_0, %c0_0] (%a[128] [64] [1]) {id = 7 : i32} : (memref<192xi32, 1 : i32>)
        %7 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 8 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u2, %r = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %g0 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
          %g1 = air.channel.get async [%u1, %g0] @ToCore[%tx, %ty] (%q[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
          %g2 = air.channel.get async [%u2, %g1] @ToCore[%tx, %ty] (%r[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
          %k0 = air.execute [%g2] {
            func.call @kernel(%q) : (memref<64xi32, 2 : i32>) -> ()
          }
          %k1 = air.execute [%k0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %k2 = air.execute [%k1] {
            func.call @kernel(%r) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
      }
    }
    return
  }
}
