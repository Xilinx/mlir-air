// RUN: air-opt %s -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s

// A memtile buffer filled three times, its first fill sent three times and
// the next two four times each (a GEMM's B blocks: one round short at the
// start). As air-to-aie's fill lock counts do, each fill carries the counts:
// it takes the previous fill's sends from the producer lock and gives its own
// to the consumer lock, and the sends run as one ring of a BD that takes one
// and gives one back. (As phases, the sends would be a finite task per run of
// them, more than a channel queues.)

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%[[M:.*]], {{[0-9]+}}) {init = 4 : i32}
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%[[M]], {{[0-9]+}}) {init = 0 : i32}
// CHECK: aie.memtile_dma(%[[M]])
// CHECK-NOT: repeat_count
// CHECK: aie.dma_start(S2MM, 0, ^[[F0:bb[0-9]+]],
// CHECK: ^[[F0]]:
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %c4_i32
// CHECK: aie.dma_bd(
// CHECK: aie.use_lock(%[[CONS]], Release, %c3_i32
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %c3_i32
// CHECK: aie.dma_bd(
// CHECK: aie.use_lock(%[[CONS]], Release, %c4_i32
// CHECK: aie.use_lock(%[[PROD]], AcquireGreaterEqual, %c4_i32
// CHECK: aie.dma_bd(
// CHECK: aie.use_lock(%[[CONS]], Release, %c4_i32
// CHECK: aie.next_bd ^[[F0]]
// CHECK: aie.dma_start(MM2S, {{[0-9]+}}, ^[[S:bb[0-9]+]],
// CHECK: ^[[S]]:
// CHECK: aie.use_lock(%[[CONS]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_bd(
// CHECK: aie.use_lock(%[[PROD]], Release, %c1_i32
// CHECK-NEXT: aie.next_bd ^[[S]]
// CHECK-NOT: repeat_count

module {
  air.channel @In [1]
  air.channel @S [1, 1]
  func.func @f(%arg0: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c64 = arith.constant 64 : index
      scf.for %j = %c0 to %c3 step %c1_l {
        %off = arith.muli %j, %c64 : index
        air.channel.put @In[%c0] (%x[%off] [%c64] [%c1_l]) {id = 1 : i32} : (memref<192xi32>)
      }
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c3_0 = arith.constant 3 : index
        %c4_0 = arith.constant 4 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        air.channel.get @In[%c0_0] (%a[] [] []) {id = 2 : i32} : (memref<64xi32, 1 : i32>)
        scf.for %i = %c0_0 to %c3_0 step %c1_0 {
          air.channel.put @S[%c0_0, %c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        }
        scf.for %r = %c0_0 to %c2_0 step %c1_0 {
          air.channel.get @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          scf.for %i = %c0_0 to %c4_0 step %c1_0 {
            air.channel.put @S[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          }
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c11_h = arith.constant 11 : index
          %u, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          scf.for %j = %c0_h to %c11_h step %c1_h {
            air.channel.get @S[%tx, %ty] (%q[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
          }
        }
      }
    }
    return
  }
}
