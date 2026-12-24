// RUN: air-opt %s -air-to-aie-direct='device=npu3 output-elf=true' | FileCheck %s

// AIE4: a shim tile's MM2S channels, as many as the target has, take the
// four host inputs; and the full ELF runs the one device as it is, named
// main, with the function's sequence.

// CHECK: aie.device(npu3) {
// CHECK-DAG: %[[S:.*]] = aie.tile(0, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_In0_0(%[[S]], MM2S, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_In1_0(%[[S]], MM2S, 1)
// CHECK-DAG: aie.shim_dma_allocation @air_In2_0(%[[S]], MM2S, 2)
// CHECK-DAG: aie.shim_dma_allocation @air_In3_0(%[[S]], MM2S, 3)
// CHECK: aie.runtime_sequence @f(
// CHECK-NOT: aiex.configure
// CHECK-NOT: aie.device

module {
  air.channel @In0 [1]
  air.channel @In1 [1]
  air.channel @In2 [1]
  air.channel @In3 [1]
  air.channel @Out0 [1]
  func.func @f(%x0: memref<64xi32>, %x1: memref<64xi32>, %x2: memref<64xi32>, %x3: memref<64xi32>, %y: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%a0=%x0, %a1=%x1, %a2=%x2, %a3=%x3, %b=%y) : memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<64xi32>, memref<256xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %p0 = air.channel.put async @In0[%c0] (%a0[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %p1 = air.channel.put async @In1[%c0] (%a1[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %p2 = air.channel.put async @In2[%c0] (%a2[] [] []) {id = 3 : i32} : (memref<64xi32>)
      %p3 = air.channel.put async @In3[%c0] (%a3[] [] []) {id = 4 : i32} : (memref<64xi32>)
      %g = air.channel.get async @Out0[%c0] (%b[] [] []) {id = 5 : i32} : (memref<256xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 1 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64 = arith.constant 64 : index
        %t, %m = air.execute -> (memref<256xi32, 1 : i32>) {
          %al = memref.alloc() : memref<256xi32, 1 : i32>
          air.execute_terminator %al : memref<256xi32, 1 : i32>
        }
        %o0 = arith.constant 0 : index
        %r0 = air.channel.get async [%t] @In0[%c0_0] (%m[%o0] [%c64] [%c1_0]) {id = 6 : i32} : (memref<256xi32, 1 : i32>)
        %o1 = arith.constant 64 : index
        %r1 = air.channel.get async [%r0] @In1[%c0_0] (%m[%o1] [%c64] [%c1_0]) {id = 7 : i32} : (memref<256xi32, 1 : i32>)
        %o2 = arith.constant 128 : index
        %r2 = air.channel.get async [%r1] @In2[%c0_0] (%m[%o2] [%c64] [%c1_0]) {id = 8 : i32} : (memref<256xi32, 1 : i32>)
        %o3 = arith.constant 192 : index
        %r3 = air.channel.get async [%r2] @In3[%c0_0] (%m[%o3] [%c64] [%c1_0]) {id = 9 : i32} : (memref<256xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c7 = arith.constant 7 : i32
          %u, %q = air.execute -> (memref<16xi32, 2 : i32>) {
            %al = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %al : memref<16xi32, 2 : i32>
          }
          memref.store %c7, %q[%c0_1] : memref<16xi32, 2 : i32>
        }
        %w = air.channel.put async [%r3] @Out0[%c0_0] (%m[] [] []) {id = 10 : i32} : (memref<256xi32, 1 : i32>)
      }
    }
    return
  }
}
