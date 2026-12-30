// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// An L1 buffer allocated outside a herd, with the herd's sizes as leading
// dimensions, each core taking its slice by tile index: each core's copy holds
// its slice only, the leading offsets of its subviews at 0, as air-to-aie
// gives it (l1_partition_slice_per_core in AIRToAIE).

// CHECK-LABEL: aie.device
// CHECK-COUNT-4: aie.buffer({{.*}}) {{.*}}: memref<1x1x8x8xf32, 2>
// CHECK-NOT: aie.buffer({{.*}}) {{.*}}: memref<1x4x8x8xf32, 2>
// CHECK: memref.subview %{{.*}}[0, 0, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x1x8x8xf32, 2>

module {
  func.func private @zero(memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) attributes {link_with = "k.o", llvm.emit_c_interface}
  func.func @async_alloc() {
    %c1 = arith.constant 1 : index
    %l = air.launch async (%ix, %iy) in (%sx=%c1, %sy=%c1) {
      %s0 = air.segment @segment_0 async {
        %c1_0 = arith.constant 1 : index
        %c4_0 = arith.constant 4 : index
        %t0, %acc = air.execute -> (memref<1x4x8x8xf32, 2>) {
          %m = memref.alloc() : memref<1x4x8x8xf32, 2>
          air.execute_terminator %m : memref<1x4x8x8xf32, 2>
        }
        %h1 = air.herd @h async [%t0] tile (%tx, %ty) in (%hx=%c1_0, %hy=%c4_0) args(%a=%acc) : memref<1x4x8x8xf32, 2> attributes {x_loc = 0, y_loc = 2} {
          %s = memref.subview %a[%tx, %ty, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : memref<1x4x8x8xf32, 2> to memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>
          %e = air.execute {
            func.call @zero(%s) : (memref<1x1x8x8xf32, strided<[256, 64, 8, 1], offset: ?>, 2>) -> ()
          }
          air.herd_terminator
        }
        %t1 = air.execute [%h1] {
          memref.dealloc %acc : memref<1x4x8x8xf32, 2>
        }
        air.segment_terminator
      }
      air.launch_terminator
    }
    return
  }
}
