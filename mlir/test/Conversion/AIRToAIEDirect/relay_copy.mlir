// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A buffer received and sent on (a relay) in one block of a branch on data,
// whose other block receives the same channel into a buffer of its own: the
// two blocks' receive buffers are one, so the send takes a copy of its own,
// as with air-to-aie.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.core
// CHECK: scf.if
// CHECK: scf.for
// CHECK: %[[V:.*]] = memref.load %[[R:.*]][
// CHECK: memref.store %[[V]], %[[S:.*]][
// CHECK: } else {
// CHECK: func.call @kernel(%[[R]],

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
        } else {
          %1 = air.channel.put async @In[%c0_1] (%x[%c64] [%c64] [%c1_1]) {id = 2 : i32} : (memref<128xi32>)
        }
        %2 = air.channel.get async @Out[%c0_1] (%y[] [] []) {id = 3 : i32} : (memref<64xi32>)
        %3 = air.segment @seg async args(%sn=%n) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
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
          %4 = air.channel.get async [%t0] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %5 = air.channel.put async [%4] @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %6 = air.channel.get async [%t1] @FromCore[%c0_0, %c0_0] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %7 = air.channel.put async [%6] @Out[%c0_0] (%b[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
          %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) args(%hn=%sn) : i32 attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
            %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
              %m = memref.alloc() : memref<64xi32, 2 : i32>
              air.execute_terminator %m : memref<64xi32, 2 : i32>
            }
            %z = arith.constant 0 : i32
            %cf = arith.cmpi eq, %hn, %z : i32
            scf.if %cf {
              %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
                %m = memref.alloc() : memref<64xi32, 2 : i32>
                air.execute_terminator %m : memref<64xi32, 2 : i32>
              }
              %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
              %10 = air.channel.put async [%9] @FromCore[%tx, %ty] (%p[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
            } else {
              %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
                %m = memref.alloc() : memref<64xi32, 2 : i32>
                air.execute_terminator %m : memref<64xi32, 2 : i32>
              }
              %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 10 : i32} : (memref<64xi32, 2 : i32>)
              func.call @kernel(%p, %q, %hn) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>, i32) -> ()
              %10 = air.channel.put async [%9] @FromCore[%tx, %ty] (%q[] [] []) {id = 11 : i32} : (memref<64xi32, 2 : i32>)
            }
          }
        }
      }
      scf.yield %0 : !air.async.token
    }
    return
  }
}
