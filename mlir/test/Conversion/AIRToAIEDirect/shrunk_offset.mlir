// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A memtile buffer an earlier pass shrank to one tile (air.shrinkage), sent
// at offsets of the buffer it was cut from, which a loop sets: past its end,
// the pattern stands at its start, as with air-to-aie.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(MM2S,
// CHECK: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = 0 len = 64)

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<256xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<256xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c100 = arith.constant 4 : index
      %c64 = arith.constant 64 : index
      %h = scf.for %i = %c0 to %c100 step %c1_1 iter_args(%tk = %c0) -> (index) {
        %o = arith.muli %i, %c64 : index
        %p = air.channel.put async @In[%c0] (%x[%o] [64] [1]) {id = 2 : i32} : (memref<256xi32>)
        scf.yield %tk : index
      }
      %s = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c100_0 = arith.constant 100 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() {air.shrinkage = true} : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %c4_0 = arith.constant 4 : index
        %c64_0 = arith.constant 64 : index
        %l = scf.for %i = %c0_0 to %c4_0 step %c1_0 iter_args(%tk = %t0) -> (!air.async.token) {
          %o = arith.muli %i, %c64_0 : index
          %g = air.channel.get async [%tk] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %p = air.channel.put async [%g] @ToCore[%c0_0, %c0_0] (%a[%o] [64] [1]) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %p : !air.async.token
        }
        %hh = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 6 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_2 = arith.constant 0 : index
          %c1_2 = arith.constant 1 : index
          %c100_2 = arith.constant 4 : index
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
