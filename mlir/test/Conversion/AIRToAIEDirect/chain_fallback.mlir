// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Nine memtile buffers in turn, each filled half from @A and half from @B and
// sent whole on @D. A lock pair per filling channel would need three BDs per
// send (the send waits for both pairs) and so more BDs than a channel's pool
// has; the buffers pass along a chain of locks instead: @A's fill, then @B's,
// then the send, one BD each.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0,
// CHECK: aie.use_lock(%[[L0:[a-z0-9_]+]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[B0:[a-z0-9_]+]] : memref<64xi32, 1 : i32> offset = 0 len = 32)
// CHECK: aie.use_lock(%[[L1:[a-z0-9_]+]], Release
// CHECK: aie.dma_start(S2MM, 1,
// CHECK: aie.use_lock(%[[L1]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[B0]] : memref<64xi32, 1 : i32> offset = 32 len = 32)
// CHECK: aie.use_lock(%[[L2:[a-z0-9_]+]], Release
// CHECK: aie.dma_start(MM2S,
// CHECK: aie.use_lock(%[[L2]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[B0]] : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK: aie.use_lock(%[[L0]], Release
// CHECK-COUNT-8: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = 0 len = 64)
// CHECK-NOT: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32>
// CHECK: aie.mem(

module {
  air.channel @A [1]
  air.channel @B [1]
  air.channel @D [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %o=%arg2) : memref<64xi32>, memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %c1h = arith.constant 1 : index
      %ha0 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 10 : i32} : (memref<64xi32>)
      %hb0 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 30 : i32} : (memref<64xi32>)
      %ha1 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 11 : i32} : (memref<64xi32>)
      %hb1 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 31 : i32} : (memref<64xi32>)
      %ha2 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 12 : i32} : (memref<64xi32>)
      %hb2 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 32 : i32} : (memref<64xi32>)
      %ha3 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 13 : i32} : (memref<64xi32>)
      %hb3 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 33 : i32} : (memref<64xi32>)
      %ha4 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 14 : i32} : (memref<64xi32>)
      %hb4 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 34 : i32} : (memref<64xi32>)
      %ha5 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 15 : i32} : (memref<64xi32>)
      %hb5 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 35 : i32} : (memref<64xi32>)
      %ha6 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 16 : i32} : (memref<64xi32>)
      %hb6 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 36 : i32} : (memref<64xi32>)
      %ha7 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 17 : i32} : (memref<64xi32>)
      %hb7 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 37 : i32} : (memref<64xi32>)
      %ha8 = air.channel.put async @A[%c0] (%x[%c0] [%c32] [%c1h]) {id = 18 : i32} : (memref<64xi32>)
      %hb8 = air.channel.put async @B[%c0] (%y[%c32] [%c32] [%c1h]) {id = 38 : i32} : (memref<64xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c32_0 = arith.constant 32 : index
        %t0 = air.wait_all async
        %tb0, %b0 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga0 = air.channel.get async [%tb0] @A[%c0_0] (%b0[%c0_0] [%c32_0] [%c1_0]) {id = 50 : i32} : (memref<64xi32, 1 : i32>)
        %gb0 = air.channel.get async [%tb0] @B[%c0_0] (%b0[%c32_0] [%c32_0] [%c1_0]) {id = 70 : i32} : (memref<64xi32, 1 : i32>)
        %pd0 = air.channel.put async [%ga0, %gb0] @D[%c0_0, %c0_0] (%b0[] [] []) {id = 90 : i32} : (memref<64xi32, 1 : i32>)
        %tb1, %b1 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga1 = air.channel.get async [%tb1] @A[%c0_0] (%b1[%c0_0] [%c32_0] [%c1_0]) {id = 51 : i32} : (memref<64xi32, 1 : i32>)
        %gb1 = air.channel.get async [%tb1] @B[%c0_0] (%b1[%c32_0] [%c32_0] [%c1_0]) {id = 71 : i32} : (memref<64xi32, 1 : i32>)
        %pd1 = air.channel.put async [%ga1, %gb1] @D[%c0_0, %c0_0] (%b1[] [] []) {id = 91 : i32} : (memref<64xi32, 1 : i32>)
        %tb2, %b2 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga2 = air.channel.get async [%tb2] @A[%c0_0] (%b2[%c0_0] [%c32_0] [%c1_0]) {id = 52 : i32} : (memref<64xi32, 1 : i32>)
        %gb2 = air.channel.get async [%tb2] @B[%c0_0] (%b2[%c32_0] [%c32_0] [%c1_0]) {id = 72 : i32} : (memref<64xi32, 1 : i32>)
        %pd2 = air.channel.put async [%ga2, %gb2] @D[%c0_0, %c0_0] (%b2[] [] []) {id = 92 : i32} : (memref<64xi32, 1 : i32>)
        %tb3, %b3 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga3 = air.channel.get async [%tb3] @A[%c0_0] (%b3[%c0_0] [%c32_0] [%c1_0]) {id = 53 : i32} : (memref<64xi32, 1 : i32>)
        %gb3 = air.channel.get async [%tb3] @B[%c0_0] (%b3[%c32_0] [%c32_0] [%c1_0]) {id = 73 : i32} : (memref<64xi32, 1 : i32>)
        %pd3 = air.channel.put async [%ga3, %gb3] @D[%c0_0, %c0_0] (%b3[] [] []) {id = 93 : i32} : (memref<64xi32, 1 : i32>)
        %tb4, %b4 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga4 = air.channel.get async [%tb4] @A[%c0_0] (%b4[%c0_0] [%c32_0] [%c1_0]) {id = 54 : i32} : (memref<64xi32, 1 : i32>)
        %gb4 = air.channel.get async [%tb4] @B[%c0_0] (%b4[%c32_0] [%c32_0] [%c1_0]) {id = 74 : i32} : (memref<64xi32, 1 : i32>)
        %pd4 = air.channel.put async [%ga4, %gb4] @D[%c0_0, %c0_0] (%b4[] [] []) {id = 94 : i32} : (memref<64xi32, 1 : i32>)
        %tb5, %b5 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga5 = air.channel.get async [%tb5] @A[%c0_0] (%b5[%c0_0] [%c32_0] [%c1_0]) {id = 55 : i32} : (memref<64xi32, 1 : i32>)
        %gb5 = air.channel.get async [%tb5] @B[%c0_0] (%b5[%c32_0] [%c32_0] [%c1_0]) {id = 75 : i32} : (memref<64xi32, 1 : i32>)
        %pd5 = air.channel.put async [%ga5, %gb5] @D[%c0_0, %c0_0] (%b5[] [] []) {id = 95 : i32} : (memref<64xi32, 1 : i32>)
        %tb6, %b6 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga6 = air.channel.get async [%tb6] @A[%c0_0] (%b6[%c0_0] [%c32_0] [%c1_0]) {id = 56 : i32} : (memref<64xi32, 1 : i32>)
        %gb6 = air.channel.get async [%tb6] @B[%c0_0] (%b6[%c32_0] [%c32_0] [%c1_0]) {id = 76 : i32} : (memref<64xi32, 1 : i32>)
        %pd6 = air.channel.put async [%ga6, %gb6] @D[%c0_0, %c0_0] (%b6[] [] []) {id = 96 : i32} : (memref<64xi32, 1 : i32>)
        %tb7, %b7 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga7 = air.channel.get async [%tb7] @A[%c0_0] (%b7[%c0_0] [%c32_0] [%c1_0]) {id = 57 : i32} : (memref<64xi32, 1 : i32>)
        %gb7 = air.channel.get async [%tb7] @B[%c0_0] (%b7[%c32_0] [%c32_0] [%c1_0]) {id = 77 : i32} : (memref<64xi32, 1 : i32>)
        %pd7 = air.channel.put async [%ga7, %gb7] @D[%c0_0, %c0_0] (%b7[] [] []) {id = 97 : i32} : (memref<64xi32, 1 : i32>)
        %tb8, %b8 = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga8 = air.channel.get async [%tb8] @A[%c0_0] (%b8[%c0_0] [%c32_0] [%c1_0]) {id = 58 : i32} : (memref<64xi32, 1 : i32>)
        %gb8 = air.channel.get async [%tb8] @B[%c0_0] (%b8[%c32_0] [%c32_0] [%c1_0]) {id = 78 : i32} : (memref<64xi32, 1 : i32>)
        %pd8 = air.channel.put async [%ga8, %gb8] @D[%c0_0, %c0_0] (%b8[] [] []) {id = 98 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c9_h = arith.constant 9 : index
          %lp = scf.for %i = %c0_h to %c9_h step %c1_h iter_args(%tk = %u0) -> (!air.async.token) {
            %gg = air.channel.get async [%tk] @D[%tx, %ty] (%q[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
            %u2 = air.execute [%gg] {
              func.call @kernel(%q) : (memref<64xi32, 2 : i32>) -> ()
            }
            scf.yield %u2 : !air.async.token
          }
        }
      }
    }
    return
  }
}
