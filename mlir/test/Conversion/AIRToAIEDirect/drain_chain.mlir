// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Four buffers, each filled once and sent on four channels. A lock pair per
// sending channel would take seven BDs a fill (28 on the receiving channel,
// more than its pool holds); instead a chain of locks passes each buffer
// from its fill to the sends in turn and back, one BD each.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[F:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, 0) {init = 1 : i32}
// CHECK-DAG: %[[S0:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, 1) {init = 0 : i32}
// CHECK-DAG: %[[S1:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, 2) {init = 0 : i32}
// CHECK-DAG: %[[S2:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, 3) {init = 0 : i32}
// CHECK-DAG: %[[S3:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, 4) {init = 0 : i32}
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM,
// CHECK: aie.use_lock(%[[F]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.use_lock(%[[S0]], Release
// CHECK-NOT: len = 0
// CHECK: aie.dma_start(MM2S,
// CHECK: aie.use_lock(%[[S0]], AcquireGreaterEqual
// CHECK: aie.dma_bd
// CHECK: aie.use_lock(%[[S1]], Release
// CHECK: aie.dma_start(MM2S,
// CHECK: aie.use_lock(%[[S1]], AcquireGreaterEqual
// CHECK: aie.dma_bd
// CHECK: aie.use_lock(%[[S2]], Release
// CHECK: aie.use_lock(%[[S3]], AcquireGreaterEqual
// CHECK: aie.dma_bd
// CHECK: aie.use_lock(%[[F]], Release

module {
  air.channel @In [1]
  air.channel @XB_0 [1, 1]
  air.channel @XB_1 [1, 1]
  air.channel @XB_2 [1, 1]
  air.channel @XB_3 [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<256xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %pin = air.channel.put async @In[%c0] (%x[] [] []) {id = 2 : i32} : (memref<256xi32>)
      %s = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %b0 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b1 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t2, %b2 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t3, %b3 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %g0 = air.channel.get async [%t0] @In[%c0_0] (%b0[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
        %g1 = air.channel.get async [%t1] @In[%c0_0] (%b1[] [] []) {id = 11 : i32} : (memref<64xi32, 1 : i32>)
        %g2 = air.channel.get async [%t2] @In[%c0_0] (%b2[] [] []) {id = 12 : i32} : (memref<64xi32, 1 : i32>)
        %g3 = air.channel.get async [%t3] @In[%c0_0] (%b3[] [] []) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %p0_0 = air.channel.put async [%g0] @XB_0[%c0_0, %c0_0] (%b0[] [] []) {id = 20 : i32} : (memref<64xi32, 1 : i32>)
        %p0_1 = air.channel.put async [%g1, %p0_0] @XB_0[%c0_0, %c0_0] (%b1[] [] []) {id = 21 : i32} : (memref<64xi32, 1 : i32>)
        %p0_2 = air.channel.put async [%g2, %p0_1] @XB_0[%c0_0, %c0_0] (%b2[] [] []) {id = 22 : i32} : (memref<64xi32, 1 : i32>)
        %p0_3 = air.channel.put async [%g3, %p0_2] @XB_0[%c0_0, %c0_0] (%b3[] [] []) {id = 23 : i32} : (memref<64xi32, 1 : i32>)
        %p1_0 = air.channel.put async [%g0] @XB_1[%c0_0, %c0_0] (%b0[] [] []) {id = 24 : i32} : (memref<64xi32, 1 : i32>)
        %p1_1 = air.channel.put async [%g1, %p1_0] @XB_1[%c0_0, %c0_0] (%b1[] [] []) {id = 25 : i32} : (memref<64xi32, 1 : i32>)
        %p1_2 = air.channel.put async [%g2, %p1_1] @XB_1[%c0_0, %c0_0] (%b2[] [] []) {id = 26 : i32} : (memref<64xi32, 1 : i32>)
        %p1_3 = air.channel.put async [%g3, %p1_2] @XB_1[%c0_0, %c0_0] (%b3[] [] []) {id = 27 : i32} : (memref<64xi32, 1 : i32>)
        %p2_0 = air.channel.put async [%g0] @XB_2[%c0_0, %c0_0] (%b0[] [] []) {id = 28 : i32} : (memref<64xi32, 1 : i32>)
        %p2_1 = air.channel.put async [%g1, %p2_0] @XB_2[%c0_0, %c0_0] (%b1[] [] []) {id = 29 : i32} : (memref<64xi32, 1 : i32>)
        %p2_2 = air.channel.put async [%g2, %p2_1] @XB_2[%c0_0, %c0_0] (%b2[] [] []) {id = 30 : i32} : (memref<64xi32, 1 : i32>)
        %p2_3 = air.channel.put async [%g3, %p2_2] @XB_2[%c0_0, %c0_0] (%b3[] [] []) {id = 31 : i32} : (memref<64xi32, 1 : i32>)
        %p3_0 = air.channel.put async [%g0] @XB_3[%c0_0, %c0_0] (%b0[] [] []) {id = 32 : i32} : (memref<64xi32, 1 : i32>)
        %p3_1 = air.channel.put async [%g1, %p3_0] @XB_3[%c0_0, %c0_0] (%b1[] [] []) {id = 33 : i32} : (memref<64xi32, 1 : i32>)
        %p3_2 = air.channel.put async [%g2, %p3_1] @XB_3[%c0_0, %c0_0] (%b2[] [] []) {id = 34 : i32} : (memref<64xi32, 1 : i32>)
        %p3_3 = air.channel.put async [%g3, %p3_2] @XB_3[%c0_0, %c0_0] (%b3[] [] []) {id = 35 : i32} : (memref<64xi32, 1 : i32>)
        %h0 = air.herd @h0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 40 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @XB_0[%tx, %ty] (%p[] [] []) {id = 50 : i32} : (memref<64xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @XB_0[%tx, %ty] (%p[] [] []) {id = 51 : i32} : (memref<64xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @XB_0[%tx, %ty] (%p[] [] []) {id = 52 : i32} : (memref<64xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x3 = air.channel.get async [%k2] @XB_0[%tx, %ty] (%p[] [] []) {id = 53 : i32} : (memref<64xi32, 2 : i32>)
          %k3 = air.execute [%x3] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 41 : i32, link_with = "kernel.o", x_loc = 1 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @XB_1[%tx, %ty] (%p[] [] []) {id = 54 : i32} : (memref<64xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @XB_1[%tx, %ty] (%p[] [] []) {id = 55 : i32} : (memref<64xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @XB_1[%tx, %ty] (%p[] [] []) {id = 56 : i32} : (memref<64xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x3 = air.channel.get async [%k2] @XB_1[%tx, %ty] (%p[] [] []) {id = 57 : i32} : (memref<64xi32, 2 : i32>)
          %k3 = air.execute [%x3] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
        %h2 = air.herd @h2 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 42 : i32, link_with = "kernel.o", x_loc = 2 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @XB_2[%tx, %ty] (%p[] [] []) {id = 58 : i32} : (memref<64xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @XB_2[%tx, %ty] (%p[] [] []) {id = 59 : i32} : (memref<64xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @XB_2[%tx, %ty] (%p[] [] []) {id = 60 : i32} : (memref<64xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x3 = air.channel.get async [%k2] @XB_2[%tx, %ty] (%p[] [] []) {id = 61 : i32} : (memref<64xi32, 2 : i32>)
          %k3 = air.execute [%x3] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
        %h3 = air.herd @h3 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 43 : i32, link_with = "kernel.o", x_loc = 3 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @XB_3[%tx, %ty] (%p[] [] []) {id = 62 : i32} : (memref<64xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @XB_3[%tx, %ty] (%p[] [] []) {id = 63 : i32} : (memref<64xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @XB_3[%tx, %ty] (%p[] [] []) {id = 64 : i32} : (memref<64xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
          %x3 = air.channel.get async [%k2] @XB_3[%tx, %ty] (%p[] [] []) {id = 65 : i32} : (memref<64xi32, 2 : i32>)
          %k3 = air.execute [%x3] {
            func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
          }
        }
      }
    }
    return
  }
}
