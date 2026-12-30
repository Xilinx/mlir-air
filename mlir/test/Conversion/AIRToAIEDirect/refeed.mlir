// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Sends repeated by air.refeed_count. A memtile buffer counted 2 is sent
// twice a fill: the fill takes and gives 2, each send 1. A core put counted 3
// sends its slot three times: the core takes and gives 3, its DMA 1 a send.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[MP:.*]] = aie.lock(%{{.*}}mem_tile{{.*}}, {{[0-9]+}}) {init = 2 : i32}
// CHECK-DAG: %[[CP:.*]] = aie.lock(%{{.*}}tile_0_2, {{[0-9]+}}) {init = 3 : i32}
// CHECK: aie.memtile_dma
// CHECK: aie.use_lock(%[[MP]], AcquireGreaterEqual, %c2_i32
// CHECK: aie.use_lock(%{{.*}}, Release, %c2_i32
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual, %c1_i32
// CHECK: aie.use_lock(%[[MP]], Release, %c1_i32
// CHECK: aie.core
// CHECK: aie.use_lock(%[[CP]], AcquireGreaterEqual, %c3_i32
// CHECK: func.call @kernel
// CHECK: aie.use_lock(%{{.*}}, Release, %c3_i32

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<192xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<192xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<192xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c64 = arith.constant 64 : index
        %c128 = arith.constant 128 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() {air.refeed_count = 2 : i32} : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<192xi32, 1 : i32>) {
          %m = memref.alloc() : memref<192xi32, 1 : i32>
          air.execute_terminator %m : memref<192xi32, 1 : i32>
        }
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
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
          %13 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {air.refeed_count = 3 : i32, id = 11 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
