// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A core receives three packet streams from the host and one from a memtile,
// all in one block, more than its two S2MM channels. The host's share one channel: their shim
// tasks share one too and reach the core in program order. The memtile's
// packets come in any order against them, so its stream keeps a channel of
// its own (on one ring of BDs they would land in the host streams' slots).

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[T:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[M:.*]] = aie.tile(0, 1)
// CHECK: aie.packet_flow(
// CHECK-NEXT: aie.packet_source<%[[M]], DMA : {{[0-9]+}}>
// CHECK-NEXT: aie.packet_dest<%[[T]], DMA : 1>
// CHECK: aie.mem(%[[T]])
// CHECK: aie.dma_start(S2MM, 0, ^[[A:bb[0-9]+]],
// CHECK: ^[[A]]:
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd ^[[A]]
// CHECK: aie.dma_start(S2MM, 1, ^[[B:bb[0-9]+]],
// CHECK: ^[[B]]:
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 2 : i32>
// CHECK: aie.next_bd ^[[B]]

module {
  air.channel @X [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @W [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @W2 [1, 1] {channel_type = "npu_dma_packet"}
  air.channel @In [1]
  air.channel @R [1, 1] {channel_type = "npu_dma_packet"}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>, %arg3: memref<128xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %w=%arg1, %w2=%arg2, %y=%arg3) : memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<128xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      air.channel.put @X[%c0, %c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      air.channel.put @W[%c0, %c0] (%w[] [] []) {id = 2 : i32} : (memref<64xi32>)
      air.channel.put @W2[%c0, %c0] (%w2[] [] []) {id = 3 : i32} : (memref<64xi32>)
      scf.for %j = %c0 to %c2 step %c1_l {
        %off = arith.muli %j, %c64 : index
        air.channel.put @In[%c0] (%y[%off] [%c64] [%c1_l]) {id = 4 : i32} : (memref<128xi32>)
      }
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        scf.for %i = %c0_0 to %c2_0 step %c1_0 {
          air.channel.get @In[%c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          air.channel.put @R[%c0_0, %c0_0] (%a[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u2, %q2 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u3, %r = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u4, %r2 = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          air.channel.get @X[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          air.channel.get @W[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
          air.channel.get @W2[%tx, %ty] (%q2[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
          air.channel.get @R[%tx, %ty] (%r[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
          air.channel.get @R[%tx, %ty] (%r2[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
