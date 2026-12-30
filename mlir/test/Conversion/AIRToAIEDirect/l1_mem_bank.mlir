// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// L1 allocs with aie.mem_bank lower to aie.buffers with that mem_bank, as
// with air-to-aie: aie-assign-buffer-addresses places each in its bank.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: aie.buffer(%{{.*}}) {mem_bank = 2 : i32, sym_name = "{{.*}}"} : memref<64xi32, 2>
// CHECK-DAG: aie.buffer(%{{.*}}) {mem_bank = 1 : i32, sym_name = "{{.*}}"} : memref<32xi32, 2>

module {
  air.channel @in [1, 1]
  air.channel @out [1, 1]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<32xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%s0=%c1, %s1=%c1) args(%a=%arg0, %b=%arg1) : memref<64xi32>, memref<32xi32> {
      %1 = air.channel.put async @in[] (%a[] [] []) : (memref<64xi32>)
      %2 = air.segment @seg async attributes {x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %3 = air.herd @h async tile (%x, %y) in (%sx=%c1_0, %sy=%c1_0) attributes {x_loc = 0 : i64, y_loc = 2 : i64} {
          %t0, %buf = air.execute -> (memref<64xi32, 2>) {
            %m = memref.alloc() {aie.mem_bank = 2 : i32} : memref<64xi32, 2>
            air.execute_terminator %m : memref<64xi32, 2>
          }
          %t1, %obuf = air.execute -> (memref<32xi32, 2>) {
            %m = memref.alloc() {aie.mem_bank = 1 : i32} : memref<32xi32, 2>
            air.execute_terminator %m : memref<32xi32, 2>
          }
          %g = air.channel.get async [%t0] @in[] (%buf[] [] []) : (memref<64xi32, 2>)
          %p = air.channel.put async [%t1] @out[] (%obuf[] [] []) : (memref<32xi32, 2>)
          %d0 = air.execute [%g] {
            memref.dealloc %buf : memref<64xi32, 2>
          }
          %d1 = air.execute [%p] {
            memref.dealloc %obuf : memref<32xi32, 2>
          }
        }
      }
      %4 = air.channel.get async @out[] (%b[] [] []) : (memref<32xi32>)
    }
    return
  }
}
