// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// One core buffer two receives take turns on: @ToCore fills it and the core
// works on it, then @ToCore2 fills it and the core works on it again. The
// core frees it to the other receive's DMA, so neither DMA overwrites it
// while the core still uses the other's data.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[F1:.*]] = aie.lock(%{{.*}}tile_0_2, 0) {init = 1 : i32}
// CHECK-DAG: %[[D1:.*]] = aie.lock(%{{.*}}tile_0_2, 1) {init = 0 : i32}
// CHECK-DAG: %[[F2:.*]] = aie.lock(%{{.*}}tile_0_2, 2) {init = 0 : i32}
// CHECK-DAG: %[[D2:.*]] = aie.lock(%{{.*}}tile_0_2, 3) {init = 0 : i32}
// CHECK: aie.mem(
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.use_lock(%[[F1]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[D1]], Release
// CHECK: aie.dma_start(S2MM, 1,
// CHECK: aie.use_lock(%[[F2]], AcquireGreaterEqual
// CHECK: aie.use_lock(%[[D2]], Release
// CHECK: aie.core(
// CHECK: aie.use_lock(%[[D1]], AcquireGreaterEqual
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%[[F2]], Release
// CHECK: aie.use_lock(%[[D2]], AcquireGreaterEqual
// CHECK: func.call @kernel(
// CHECK: aie.use_lock(%[[F1]], Release

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @ToCore2 [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %t1, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %55 = air.channel.put async [%5] @ToCore2[%c0_0, %c0_0] (%a[] [] []) {id = 30 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%9, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %99 = air.channel.get async [%u2] @ToCore2[%tx, %ty] (%p[] [] []) {id = 31 : i32} : (memref<64xi32, 2 : i32>)
          %u3 = air.execute [%99] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %10 = air.channel.put async [%u3] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
