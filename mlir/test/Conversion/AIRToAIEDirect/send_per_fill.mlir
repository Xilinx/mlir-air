// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer the program fills once and sends a hundred times, more
// than a lock counts, with no re-feed count: as air-to-aie's circular BDs
// do, the buffer takes a fill per send (the stream brings one each time),
// a lock pair counting one.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: %[[FREE:.*]] = aie.lock(%{{.*}}mem_tile_{{[0-9]+}}_1, {{[0-9]+}}) {init = 1 : i32}
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM,
// CHECK: aie.use_lock(%[[FREE]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[BUF:[a-z0-9_]+]] : memref<64xi32, 1 : i32>
// CHECK: aie.next_bd
// CHECK: aie.dma_start(MM2S,
// CHECK: aie.dma_bd(%[[BUF]] : memref<64xi32, 1 : i32>
// CHECK: aie.use_lock(%[[FREE]], Release

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<6400xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<6400xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c100 = arith.constant 100 : index
      %c64 = arith.constant 64 : index
      %h = scf.for %i = %c0 to %c100 step %c1_1 iter_args(%tk = %c0) -> (index) {
        %o = arith.muli %i, %c64 : index
        %p = air.channel.put async @In[%c0] (%x[%o] [64] [1]) {id = 2 : i32} : (memref<6400xi32>)
        scf.yield %tk : index
      }
      %s = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c100_0 = arith.constant 100 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %g = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
        %l = scf.for %i = %c0_0 to %c100_0 step %c1_0 iter_args(%tk = %g) -> (!air.async.token) {
          %p = air.channel.put async [%tk] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %p : !air.async.token
        }
        %hh = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 6 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_2 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c100_2 = arith.constant 100 : index
          %u0, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %r = scf.for %i = %c0_2 to %c100_2 step %c1_2 iter_args(%tk = %u0) -> (!air.async.token) {
            %g2 = air.channel.get async [%tk] @ToCore[%tx, %ty] (%q[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
            %k = air.execute [%g2] {
              func.call @kernel(%q) : (memref<64xi32, 2 : i32>) -> ()
            }
            scf.yield %k : !air.async.token
          }
        }
      }
    }
    return
  }
}
