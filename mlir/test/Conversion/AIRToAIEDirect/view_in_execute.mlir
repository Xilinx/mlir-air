// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// A core reads what it receives through a memref.view that air-dependency
// wrapped in an air.execute: the view's uses are those of the execute's
// result. The slot is the DMA's again only after the kernel that reads the
// view, not as soon as the view is taken.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.core(
// CHECK: scf.for
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK-NOT: aie.use_lock
// CHECK: memref.view
// CHECK-NOT: aie.use_lock
// CHECK: func.call @kernel(
// CHECK-NEXT: arith.constant 1 : i32
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  func.func private @kernel(memref<8x16xbf16, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<512xi8>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<512xi8> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1_l = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c256 = arith.constant 256 : index
      scf.for %j = %c0 to %c2 step %c1_l {
        %off = arith.muli %j, %c256 : index
        air.channel.put @In[%c0] (%x[%off] [%c256] [%c1_l]) {id = 1 : i32} : (memref<512xi8>)
      }
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %t0, %a = air.execute -> (memref<256xi8, 1 : i32>) {
          %m = memref.alloc() : memref<256xi8, 1 : i32>
          air.execute_terminator %m : memref<256xi8, 1 : i32>
        }
        scf.for %i = %c0_0 to %c2_0 step %c1_0 {
          air.channel.get @In[%c0_0] (%a[] [] []) {id = 2 : i32} : (memref<256xi8, 1 : i32>)
          air.channel.put @ToCore[%c0_0, %c0_0] (%a[] [] []) {id = 3 : i32} : (memref<256xi8, 1 : i32>)
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c2_h = arith.constant 2 : index
          scf.for %j = %c0_h to %c2_h step %c1_h {
            %u, %p = air.execute -> (memref<256xi8, 2 : i32>) {
              %m = memref.alloc() : memref<256xi8, 2 : i32>
              air.execute_terminator %m : memref<256xi8, 2 : i32>
            }
            air.channel.get @ToCore[%tx, %ty] (%p[] [] []) {id = 4 : i32} : (memref<256xi8, 2 : i32>)
            %w, %v = air.execute -> (memref<8x16xbf16, 2 : i32>) {
              %vv = memref.view %p[%c0_h][] : memref<256xi8, 2 : i32> to memref<8x16xbf16, 2 : i32>
              air.execute_terminator %vv : memref<8x16xbf16, 2 : i32>
            }
            %k = air.execute [%w] {
              func.call @kernel(%v) : (memref<8x16xbf16, 2 : i32>) -> ()
            }
            %d = air.execute [%k] {
              memref.dealloc %p : memref<256xi8, 2 : i32>
            }
          }
        }
      }
    }
    return
  }
}
