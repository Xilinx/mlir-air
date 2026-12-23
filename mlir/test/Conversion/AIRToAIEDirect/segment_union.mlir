// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// The segment's branch on the loop's induction variable takes blocks with
// different transfers: the first run receives a buffer and sends it on, the
// others send it again from a loop. One device serves every run, so its
// memtile program has both blocks' transfers, the loop cut to one turn.

// The buffer is received once and sent twice per round: once for each
// block.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 1, ^[[FILL:bb[0-9]+]],
// CHECK: ^[[FILL]]:
// CHECK: aie.use_lock(%[[PROD:.*]], AcquireGreaterEqual, %[[TWO:.*]])
// CHECK-NEXT: aie.dma_bd(%[[A:[a-z0-9_]+]] : memref<64xi32, 1 : i32>
// CHECK: aie.next_bd ^[[FILL]]
// CHECK: aie.dma_start(MM2S, 0, ^[[S0:bb[0-9]+]],
// CHECK: ^[[S0]]:
// CHECK: aie.dma_bd(%[[A]] :
// CHECK: aie.use_lock(%[[PROD]], Release
// CHECK: aie.next_bd ^[[S1:bb[0-9]+]]
// CHECK: ^[[S1]]:
// CHECK: aie.dma_bd(%[[A]] :
// CHECK: aie.use_lock(%[[PROD]], Release
// CHECK: aie.next_bd ^[[S0]]
// CHECK: aie.runtime_sequence @f(
// CHECK-NOT: aie.device
// CHECK-NOT: air.direct_unsupported

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<128xi32>, %arg1: memref<64xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %t = air.wait_all async
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%d = %t) -> (!air.async.token) {
      %0 = air.launch async [%d] (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %li=%i) : memref<128xi32>, memref<64xi32>, index attributes {id = 1 : i32} {
        %c0_1 = arith.constant 0 : index
        %c5 = arith.constant 5 : i32
        %c64 = arith.constant 64 : index
        %c1_1 = arith.constant 1 : index
        %first = arith.cmpi eq, %li, %c0_1 : index
        %c0_i32 = arith.constant 0 : i32
        %n = arith.select %first, %c0_i32, %c5 : i32
        scf.if %first {
          %1 = air.channel.put async @In[%c0_1] (%x[%c0_1] [%c64] [%c1_1]) {id = 1 : i32} : (memref<128xi32>)
        }
        %2 = air.channel.get async @Out[%c0_1] (%y[] [] []) {id = 3 : i32} : (memref<64xi32>)
        %3 = air.segment @seg async args(%sn=%n, %si=%li) : i32, index attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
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
          %sf = arith.cmpi eq, %si, %c0_0 : index
          %c4_0 = arith.constant 4 : index
          %w = scf.if %sf -> (!air.async.token) {
            %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
            %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
            scf.yield %5 : !air.async.token
          } else {
            %l = scf.for %j = %c0_0 to %c4_0 step %c1_0 iter_args(%tk = %t0) -> (!air.async.token) {
              %5 = air.channel.put async [%tk] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
              scf.yield %5 : !air.async.token
            }
            scf.yield %l : !air.async.token
          }
          %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
          %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
            %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %z = arith.constant 0 : i32
            %cf = arith.cmpi eq, %hn, %z : i32
            scf.if %cf {
              %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
              func.call @kernel(%p, %q, %hn) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) -> ()
            }
            %u2 = air.wait_all async [%u1]
            %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
          }
        }
      }
      scf.yield %0 : !air.async.token
    }
    return
  }
}
