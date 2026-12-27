// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer filled twice, the whole of it each time, then sent twice:
// the first fill would be overwritten unread, so, as air-to-aie pairs them,
// the first send takes the first fill and the second the second. The buffer
// goes round a fill and a send at a time, on locks that count one, not along
// a chain that takes both fills before either send.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM
// CHECK: aie.use_lock(%[[E:.*]], AcquireGreaterEqual, %c1_i32{{.*}})
// CHECK: aie.dma_bd(%[[A:.*]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.use_lock(%[[F:.*]], Release, %c1_i32{{.*}})
// CHECK: aie.next_bd
// CHECK: aie.dma_start(MM2S
// CHECK: aie.use_lock(%[[F]], AcquireGreaterEqual, %c1_i32{{.*}})
// CHECK: aie.dma_bd(%[[A]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.use_lock(%[[E]], Release, %c1_i32{{.*}})

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<128xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<128xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %1 = air.channel.put async @In[%c0] (%x[%c0] [%c64] [%c1_1]) {id = 1 : i32} : (memref<128xi32>)
      %p1 = air.channel.put async [%1] @In[%c0] (%x[%c64] [%c64] [%c1_1]) {id = 12 : i32} : (memref<128xi32>)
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
        %g4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 3 : i32} : (memref<64xi32, 1 : i32>)
        %4 = air.channel.get async [%g4] @In[%c0_0] (%a[] [] []) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %p5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %5 = air.channel.put async [%p5] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 15 : i32} : (memref<64xi32, 1 : i32>)
        %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
        %9 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 8 : i32} : (memref<64xi32, 1 : i32>)
        %10 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %v0, %r = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %11 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
          %12 = air.channel.get async [%v0] @ToCore[%tx, %ty] (%r[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%11, %12, %u1] {
            func.call @kernel(%p, %r, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %13 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
