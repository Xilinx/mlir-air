// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two cores of a herd each write half of an L1 buffer the herd is given, and
// the first sends it with its DMA, once per iteration. The writers hand the
// buffer to the DMA as to a reader: each takes the producer lock around its
// own writes only and gives the consumer lock, and the DMA takes both
// writers' at a time. (A mutex held by one writer over its whole loop would
// keep the other from its half until that loop ends, and the DMA would send
// before the other half is written.)

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-NOT: mutex
// CHECK-DAG: %[[T:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 0 : i32, sym_name = "shared_l10_cons_lock"}
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%[[T]], {{[0-9]+}}) {init = 2 : i32, sym_name = "shared_l10_prod_lock"}
// CHECK-DAG: %[[BUF:.*]] = aie.buffer(%[[T]]) {sym_name = "shared_l10"} : memref<16xi32, 2 : i32>
// CHECK: aie.mem(%[[T]])
// CHECK: %[[TWO:.*]] = arith.constant 2 : i32
// CHECK-NEXT: aie.use_lock(%[[CONS]], AcquireGreaterEqual, %[[TWO]])
// CHECK-NEXT: aie.dma_bd(%[[BUF]] : memref<16xi32, 2 : i32> offset = 0 len = 16)
// CHECK-NEXT: %[[TWO2:.*]] = arith.constant 2 : i32
// CHECK-NEXT: aie.use_lock(%[[PROD]], Release, %[[TWO2]])
// CHECK: aie.core(%[[T]])
// CHECK: scf.for
// CHECK-NOT: aie.use_lock
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: memref.store %{{.*}}, %[[BUF]][%{{.*}}]
// CHECK-NEXT: arith.constant 1 : i32
// CHECK-NEXT: aie.use_lock(%[[CONS]], Release, %{{.*}})
// CHECK-NEXT: }
// CHECK: aie.core(%{{.*}}tile_0_3)
// CHECK: scf.for
// CHECK-NOT: aie.use_lock
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %{{.*}})
// CHECK-NEXT: memref.store %{{.*}}, %[[BUF]][%{{.*}}]
// CHECK-NEXT: arith.constant 1 : i32
// CHECK-NEXT: aie.use_lock(%[[CONS]], Release, %{{.*}})
// CHECK-NEXT: }

module {
  air.channel @Out [1]
  air.channel @FromCore [1, 1]
  func.func @f(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%y=%arg0) : memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      scf.for %j = %c0 to %c4 step %c1_l {
        %off = arith.muli %j, %c16 : index
        air.channel.get @Out[%c0] (%y[%off] [%c16] [%c1_l]) {id = 1 : i32} : (memref<64xi32>)
      }
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c4_0 = arith.constant 4 : index
        %t0, %b = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        scf.for %j = %c0_0 to %c4_0 step %c1_0 {
          air.channel.get @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 2 : i32} : (memref<16xi32, 1 : i32>)
          air.channel.put @Out[%c0_0] (%b[] [] []) {id = 3 : i32} : (memref<16xi32, 1 : i32>)
        }
        %ts, %s = air.execute -> (memref<16xi32, 2 : i32>) {
          %m = memref.alloc() : memref<16xi32, 2 : i32>
          air.execute_terminator %m : memref<16xi32, 2 : i32>
        }
        %5 = air.herd @g async [%ts] tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2_0) args(%hs=%s) : memref<16xi32, 2 : i32> attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c4_1 = arith.constant 4 : index
          %c8_1 = arith.constant 8 : index
          scf.for %i = %c0_1 to %c4_1 step %c1_1 {
            %v = arith.index_cast %i : index to i32
            %first = arith.cmpi eq, %ty, %c0_1 : index
            scf.if %first {
              memref.store %v, %hs[%c0_1] : memref<16xi32, 2 : i32>
              air.channel.put @FromCore[%c0_1, %c0_1] (%hs[] [] []) {id = 4 : i32} : (memref<16xi32, 2 : i32>)
            } else {
              memref.store %v, %hs[%c8_1] : memref<16xi32, 2 : i32>
            }
          }
        }
      }
    }
    return
  }
}
