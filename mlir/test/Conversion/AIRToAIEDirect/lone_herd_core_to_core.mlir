// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A herd with no segment around it, two cores in a column: the first takes
// the host's buffer and sends its result straight to the second, which sends
// to the host. The device takes the herd's name; the cores' DMAs connect
// directly.

// CHECK-LABEL: aie.device(npu2) @h
// CHECK-DAG: %[[A:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[B:.*]] = aie.tile(0, 3)
// CHECK-DAG: aie.flow(%[[A]], DMA : {{[0-9]}}, %[[B]], DMA : {{[0-9]}})
// CHECK: aie.core(%[[A]])
// CHECK: func.call @kernel(
// CHECK: aie.core(%[[B]])
// CHECK: func.call @kernel(
// CHECK: aie.runtime_sequence @f

module {
  air.channel @In [1, 1]
  air.channel @Mid [1, 1]
  air.channel @Out [1, 1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_0 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %1 = air.channel.put async @In[%c0, %c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0, %c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c2) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
        %c0_1 = arith.constant 0 : index
        %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
          %m = memref.alloc() : memref<64xi32, 2 : i32>
          air.execute_terminator %m : memref<64xi32, 2 : i32>
        }
        %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
          %m = memref.alloc() : memref<64xi32, 2 : i32>
          air.execute_terminator %m : memref<64xi32, 2 : i32>
        }
        %first = arith.cmpi eq, %ty, %c0_1 : index
        %4 = scf.if %first -> (!air.async.token) {
          %g = air.channel.get async [%u0] @In[%c0_1, %c0_1] (%p[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
          %k = air.execute [%g, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %s = air.channel.put async [%k] @Mid[%c0_1, %c0_1] (%q[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
          scf.yield %s : !air.async.token
        } else {
          %g = air.channel.get async [%u0] @Mid[%c0_1, %c0_1] (%p[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
          %k = air.execute [%g, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %s = air.channel.put async [%k] @Out[%c0_1, %c0_1] (%q[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
          scf.yield %s : !air.async.token
        }
      }
    }
    return
  }
}
