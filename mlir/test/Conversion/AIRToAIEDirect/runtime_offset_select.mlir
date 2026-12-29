// RUN: air-opt %s -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s

// A launch in a loop, its host transfer at an offset that picks, on the
// loop's iteration, between a function argument scaled and 0. The loop
// unrolls, so each run's offset is known but for the argument: in ELF
// output, which holds no value computed at run time, the run that picks the
// argument takes it as a scratchpad parameter, as air-to-aie's does once its
// sequence unrolls, and the other runs at offset 0.

// CHECK: aiex.scratchpad_parameter @__air_param_argoff_2_x2_p0 : i32
// CHECK: aie.runtime_sequence @seg_sequence(
// CHECK-NOT: arith.select
// CHECK: aie.dma_bd(%arg0 : memref<128xi32> offset = 0 len = 64
// CHECK-NOT: offset_parameter
// CHECK: aie.dma_bd(%arg0 : memref<128xi32> offset = 0 len = 64 {{.*}}offset_parameter = @__air_param_argoff_2_x2_p0

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<128xi32>, %arg1: memref<64xi32>, %n: index) {
    %c0_f = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2_f = arith.constant 2 : index
    %init = air.wait_all async
    %r = scf.for %it = %c0_f to %c2_f step %c1 iter_args(%tk = %init) -> (!air.async.token) {
    %0 = air.launch async [%tk] (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %ln=%n, %li=%it) : memref<128xi32>, memref<64xi32>, index, index attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c2 = arith.constant 2 : index
      %second = arith.cmpi eq, %li, %c1_1 : index
      %o2 = arith.muli %ln, %c2 : index
      %o = arith.select %second, %o2, %c0 : index
      %1 = air.channel.put async @In[%c0] (%x[%o] [%c64] [%c1_1]) {id = 1 : i32} : (memref<128xi32>)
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
          %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[0, 0] [8, 8] [1, 8]) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%9, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    scf.yield %0 : !air.async.token
    }
    return
  }
}
