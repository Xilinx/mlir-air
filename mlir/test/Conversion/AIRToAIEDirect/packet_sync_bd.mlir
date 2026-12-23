// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s
// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s --check-prefix=NOPKT

// A packet stream fills a memtile buffer that two channels send: the
// receive waits for both with a zero-length BD. That BD moves no packet,
// so it carries no packet id (a zero-length BD with packets enabled is
// undefined); the data BD does.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM,
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 0){{$}}
// CHECK: aie.dma_bd({{.*}} offset = 0 len = 64) {packet = #aie.packet_info<pkt_id = {{[0-9]+}}>}

// NOPKT-NOT: len = 0) {packet

module {
  air.channel @In [1] {channel_type = "npu_dma_packet"}
  air.channel @X0 [1, 1]
  air.channel @X1 [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %2 = air.segment @seg async attributes {id = 3 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %t0, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %l = scf.for %i = %c0_0 to %c2_0 step %c1_0 iter_args(%tk = %t0) -> (!air.async.token) {
          %3 = air.channel.get async [%tk] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %4 = air.channel.put async [%3] @X0[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %5 = air.channel.put async [%3] @X1[%c0_0, %c0_0] (%a[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %6 = air.wait_all async [%4, %5]
          scf.yield %6 : !air.async.token
        }
        %h0 = air.herd @h0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 7 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c2_1 = arith.constant 2 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %r = scf.for %i = %c0_1 to %c2_1 step %c1_1 iter_args(%tk = %u0) -> (!air.async.token) {
            %9 = air.channel.get async [%tk] @X0[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
            %k = air.execute [%9] {
              func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
            }
            scf.yield %k : !air.async.token
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 9 : i32, link_with = "kernel.o", x_loc = 1 : i64, y_loc = 2 : i64} {
          %c0_1 = arith.constant 0 : index
          %c1_1 = arith.constant 1 : index
          %c2_1 = arith.constant 2 : index
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %r = scf.for %i = %c0_1 to %c2_1 step %c1_1 iter_args(%tk = %u0) -> (!air.async.token) {
            %9 = air.channel.get async [%tk] @X1[%tx, %ty] (%p[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
            %k = air.execute [%9] {
              func.call @kernel(%p) : (memref<64xi32, 2 : i32>) -> ()
            }
            scf.yield %k : !air.async.token
          }
        }
      }
    }
    return
  }
}
