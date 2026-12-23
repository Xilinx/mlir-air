// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer filled on two channels, twice on each, then sent: a
// counting lock pair per channel (its transfers run in order), the send
// taking each pair's two credits.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[P0:.*]] = aie.lock(%{{.*}}mem_tile{{.*}}, {{[0-9]+}}) {init = 2 : i32}
// CHECK: aie.memtile_dma
// CHECK: aie.use_lock(%[[P0]], AcquireGreaterEqual, %c1_i32
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %c2_i32
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %c2_i32

module {
  air.channel @In [2]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %c16 = arith.constant 16 : index
      %1 = air.channel.put async @In[%c0] (%x[%c0] [%c32] [%c1_1]) {id = 1 : i32} : (memref<64xi32>)
      %p1 = air.channel.put async @In[%c1_1] (%x[%c32] [%c32] [%c1_1]) {id = 12 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<192xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64 = arith.constant 64 : index
        %c128 = arith.constant 128 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<192xi32, 1 : i32>) {
          %m = memref.alloc() : memref<192xi32, 1 : i32>
          air.execute_terminator %m : memref<192xi32, 1 : i32>
        }
        %c16_0 = arith.constant 16 : index
        %c32_0 = arith.constant 32 : index
        %c48 = arith.constant 48 : index
        %g0 = air.channel.get async [%t0] @In[%c0_0] (%a[%c0_0] [%c16_0] [%c1_0]) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %g1 = air.channel.get async [%g0] @In[%c0_0] (%a[%c16_0] [%c16_0] [%c1_0]) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %g2 = air.channel.get async [%t0] @In[%c1_0] (%a[%c32_0] [%c16_0] [%c1_0]) {id = 14 : i32} : (memref<64xi32, 1 : i32>)
        %4 = air.channel.get async [%g2, %g1] @In[%c1_0] (%a[%c48] [%c16_0] [%c1_0]) {id = 15 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[%c0_0] [%c64] [%c1_0]) {id = 5 : i32} : (memref<192xi32, 1 : i32>)
        %7 = air.channel.get async [%6] @FromCore[%c0_0, %c0_0] (%b[%c64] [%c64] [%c1_0]) {id = 6 : i32} : (memref<192xi32, 1 : i32>)
        %8 = air.channel.get async [%7] @FromCore[%c0_0, %c0_0] (%b[%c128] [%c64] [%c1_0]) {id = 7 : i32} : (memref<192xi32, 1 : i32>)
        %9 = air.channel.put async [%8] @Out[%c0_0] (%b[] [] []) {id = 8 : i32} : (memref<192xi32, 1 : i32>)
        %10 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %11 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
          %12 = air.channel.get async [%11] @ToCore[%tx, %ty] (%p[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%12, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %13 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
