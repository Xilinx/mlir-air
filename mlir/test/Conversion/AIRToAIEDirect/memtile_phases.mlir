// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer filled from the host, sent to two cores a half each,
// filled back from them in place, and sent to the host: its uses do not
// repeat within a run, so each phase (one fill, two sends, two fills, one
// send) waits on a lock the one before it releases, as many times over as
// it takes; the last phase gives the first its lock back.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[L0:.*]] = aie.lock(%[[M:.*]], {{[0-9]+}}) {init = 1 : i32}
// CHECK-DAG: %[[L1:.*]] = aie.lock(%[[M]], {{[0-9]+}}) {init = 0 : i32}
// CHECK-DAG: %[[L2:.*]] = aie.lock(%[[M]], {{[0-9]+}}) {init = 0 : i32}
// CHECK-DAG: %[[L3:.*]] = aie.lock(%[[M]], {{[0-9]+}}) {init = 0 : i32}
// CHECK: aie.memtile_dma
// From the host: takes the first phase's lock, gives the sends two.
// CHECK: aie.use_lock(%[[L0]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 64)
// CHECK: aie.use_lock(%[[L1]], Release, %c2_i32
// To each core, and back from it: a credit each way.
// CHECK: aie.use_lock(%[[L1]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 32)
// CHECK: aie.use_lock(%[[L2]], Release, %c1_i32
// CHECK: aie.use_lock(%[[L1]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd({{.*}} offset = 32 len = 32)
// CHECK: aie.use_lock(%[[L2]], Release, %c1_i32
// CHECK: aie.use_lock(%[[L2]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 32)
// CHECK: aie.use_lock(%[[L3]], Release, %c1_i32
// CHECK: aie.use_lock(%[[L2]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd({{.*}} offset = 32 len = 32)
// CHECK: aie.use_lock(%[[L3]], Release, %c1_i32
// To the host, once both are back.
// CHECK: aie.use_lock(%[[L3]], AcquireGreaterEqual, %c2_i32
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 64)
// CHECK: aie.use_lock(%[[L0]], Release, %c1_i32

module {
  air.channel @In [1]
  air.channel @Out [1]
  air.channel @S [1, 2]
  air.channel @R [1, 2]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c32 = arith.constant 32 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @S[%c0_0, %c0_0] (%a[%c0_0] [%c32] [%c1_0]) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.put async [%4] @S[%c0_0, %c1_0] (%a[%c32] [%c32] [%c1_0]) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.get async [%5] @R[%c0_0, %c0_0] (%a[%c0_0] [%c32] [%c1_0]) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.channel.get async [%6] @R[%c0_0, %c1_0] (%a[%c32] [%c32] [%c1_0]) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
        %9 = air.channel.put async [%7, %8] @Out[%c0_0] (%a[] [] []) {id = 8 : i32} : (memref<64xi32, 1 : i32>)
        %10 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %q = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %11 = air.channel.get async [%u0] @S[%tx, %ty] (%q[] [] []) {id = 9 : i32} : (memref<32xi32, 2 : i32>)
          %12 = air.channel.put async [%11] @R[%tx, %ty] (%q[] [] []) {id = 10 : i32} : (memref<32xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
