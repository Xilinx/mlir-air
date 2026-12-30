// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Two groups pinned to memtile column 0. A (three buffers, each filled
// once and sent on four channels) fits there with a lock pair per channel,
// seven BDs a fill; then B (a buffer of nine receives) does not. The
// buffers already on the column take the cheaper form, a chain of locks
// through the sends (one BD a fill), and B keeps its column.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-COUNT-3: aie.buffer(%{{.*}}mem_tile_0_1) {{.*}} : memref<16xi32, 1 : i32>
// CHECK: aie.buffer(%{{.*}}mem_tile_0_1) {{.*}} : memref<144xi32, 1 : i32>
// CHECK: aie.memtile_dma(%{{.*}}mem_tile_0_1)
// CHECK-NOT: len = 0)
// CHECK: aie.end

module {
  air.channel @AIn [1]
  air.channel @BIn [1]
  air.channel @X0 [1, 1]
  air.channel @X1 [1, 1]
  air.channel @X2 [1, 1]
  air.channel @X3 [1, 1]
  air.channel @Y [1, 1]
  func.func private @kernel(memref<16xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func private @kernel2(memref<144xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<48xi32>, %arg1: memref<144xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %z=%arg1) : memref<48xi32>, memref<144xi32> attributes {id = 1 : i32} {
      %k0c = arith.constant 0 : index
      %pa = air.channel.put async @AIn[%k0c] (%x[] [] []) {id = 2 : i32} : (memref<48xi32>)
      %pz = air.channel.put async @BIn[%k0c] (%z[] [] []) {id = 3 : i32} : (memref<144xi32>)
      %s = air.segment @seg async attributes {id = 4 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %ta0, %a0 = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %ga0 = air.channel.get async [%ta0] @AIn[%c0_0] (%a0[] [] []) {id = 10 : i32} : (memref<16xi32, 1 : i32>)
        %ta1, %a1 = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %ga1 = air.channel.get async [%ta1] @AIn[%c0_0] (%a1[] [] []) {id = 11 : i32} : (memref<16xi32, 1 : i32>)
        %ta2, %a2 = air.execute -> (memref<16xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<16xi32, 1 : i32>
          air.execute_terminator %m : memref<16xi32, 1 : i32>
        }
        %ga2 = air.channel.get async [%ta2] @AIn[%c0_0] (%a2[] [] []) {id = 12 : i32} : (memref<16xi32, 1 : i32>)
        %pa0_0 = air.channel.put async [%ga0] @X0[%c0_0, %c0_0] (%a0[] [] []) {id = 20 : i32} : (memref<16xi32, 1 : i32>)
        %pa0_1 = air.channel.put async [%ga1, %pa0_0] @X0[%c0_0, %c0_0] (%a1[] [] []) {id = 21 : i32} : (memref<16xi32, 1 : i32>)
        %pa0_2 = air.channel.put async [%ga2, %pa0_1] @X0[%c0_0, %c0_0] (%a2[] [] []) {id = 22 : i32} : (memref<16xi32, 1 : i32>)
        %pa1_0 = air.channel.put async [%ga0] @X1[%c0_0, %c0_0] (%a0[] [] []) {id = 23 : i32} : (memref<16xi32, 1 : i32>)
        %pa1_1 = air.channel.put async [%ga1, %pa1_0] @X1[%c0_0, %c0_0] (%a1[] [] []) {id = 24 : i32} : (memref<16xi32, 1 : i32>)
        %pa1_2 = air.channel.put async [%ga2, %pa1_1] @X1[%c0_0, %c0_0] (%a2[] [] []) {id = 25 : i32} : (memref<16xi32, 1 : i32>)
        %pa2_0 = air.channel.put async [%ga0] @X2[%c0_0, %c0_0] (%a0[] [] []) {id = 26 : i32} : (memref<16xi32, 1 : i32>)
        %pa2_1 = air.channel.put async [%ga1, %pa2_0] @X2[%c0_0, %c0_0] (%a1[] [] []) {id = 27 : i32} : (memref<16xi32, 1 : i32>)
        %pa2_2 = air.channel.put async [%ga2, %pa2_1] @X2[%c0_0, %c0_0] (%a2[] [] []) {id = 28 : i32} : (memref<16xi32, 1 : i32>)
        %pa3_0 = air.channel.put async [%ga0] @X3[%c0_0, %c0_0] (%a0[] [] []) {id = 29 : i32} : (memref<16xi32, 1 : i32>)
        %pa3_1 = air.channel.put async [%ga1, %pa3_0] @X3[%c0_0, %c0_0] (%a1[] [] []) {id = 30 : i32} : (memref<16xi32, 1 : i32>)
        %pa3_2 = air.channel.put async [%ga2, %pa3_1] @X3[%c0_0, %c0_0] (%a2[] [] []) {id = 31 : i32} : (memref<16xi32, 1 : i32>)
        %tb, %bb = air.execute -> (memref<144xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<144xi32, 1 : i32>
          air.execute_terminator %m : memref<144xi32, 1 : i32>
        }
        %gb0 = air.channel.get async [%tb] @BIn[%c0_0] (%bb[0] [16] [1]) {id = 40 : i32} : (memref<144xi32, 1 : i32>)
        %gb1 = air.channel.get async [%gb0] @BIn[%c0_0] (%bb[16] [16] [1]) {id = 41 : i32} : (memref<144xi32, 1 : i32>)
        %gb2 = air.channel.get async [%gb1] @BIn[%c0_0] (%bb[32] [16] [1]) {id = 42 : i32} : (memref<144xi32, 1 : i32>)
        %gb3 = air.channel.get async [%gb2] @BIn[%c0_0] (%bb[48] [16] [1]) {id = 43 : i32} : (memref<144xi32, 1 : i32>)
        %gb4 = air.channel.get async [%gb3] @BIn[%c0_0] (%bb[64] [16] [1]) {id = 44 : i32} : (memref<144xi32, 1 : i32>)
        %gb5 = air.channel.get async [%gb4] @BIn[%c0_0] (%bb[80] [16] [1]) {id = 45 : i32} : (memref<144xi32, 1 : i32>)
        %gb6 = air.channel.get async [%gb5] @BIn[%c0_0] (%bb[96] [16] [1]) {id = 46 : i32} : (memref<144xi32, 1 : i32>)
        %gb7 = air.channel.get async [%gb6] @BIn[%c0_0] (%bb[112] [16] [1]) {id = 47 : i32} : (memref<144xi32, 1 : i32>)
        %gb8 = air.channel.get async [%gb7] @BIn[%c0_0] (%bb[128] [16] [1]) {id = 48 : i32} : (memref<144xi32, 1 : i32>)
        %pb = air.channel.put async [%gb8] @Y[%c0_0, %c0_0] (%bb[] [] []) {id = 50 : i32} : (memref<144xi32, 1 : i32>)
        %h0 = air.herd @h0 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 60 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @X0[%tx, %ty] (%p[] [] []) {id = 70 : i32} : (memref<16xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @X0[%tx, %ty] (%p[] [] []) {id = 71 : i32} : (memref<16xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @X0[%tx, %ty] (%p[] [] []) {id = 72 : i32} : (memref<16xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 61 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 3 : i64} {
          %u0, %p = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @X1[%tx, %ty] (%p[] [] []) {id = 73 : i32} : (memref<16xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @X1[%tx, %ty] (%p[] [] []) {id = 74 : i32} : (memref<16xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @X1[%tx, %ty] (%p[] [] []) {id = 75 : i32} : (memref<16xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
        }
        %h2 = air.herd @h2 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 62 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 4 : i64} {
          %u0, %p = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @X2[%tx, %ty] (%p[] [] []) {id = 76 : i32} : (memref<16xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @X2[%tx, %ty] (%p[] [] []) {id = 77 : i32} : (memref<16xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @X2[%tx, %ty] (%p[] [] []) {id = 78 : i32} : (memref<16xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
        }
        %h3 = air.herd @h3 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 63 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 5 : i64} {
          %u0, %p = air.execute -> (memref<16xi32, 2 : i32>) {
            %m = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %m : memref<16xi32, 2 : i32>
          }
          %x0 = air.channel.get async [%u0] @X3[%tx, %ty] (%p[] [] []) {id = 79 : i32} : (memref<16xi32, 2 : i32>)
          %k0 = air.execute [%x0] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x1 = air.channel.get async [%k0] @X3[%tx, %ty] (%p[] [] []) {id = 80 : i32} : (memref<16xi32, 2 : i32>)
          %k1 = air.execute [%x1] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
          %x2 = air.channel.get async [%k1] @X3[%tx, %ty] (%p[] [] []) {id = 81 : i32} : (memref<16xi32, 2 : i32>)
          %k2 = air.execute [%x2] {
            func.call @kernel(%p) : (memref<16xi32, 2 : i32>) -> ()
          }
        }
        %hy = air.herd @hy async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 90 : i32, link_with = "kernel.o", x_loc = 1 : i64, y_loc = 2 : i64} {
          %u0, %q = air.execute -> (memref<144xi32, 2 : i32>) {
            %m = memref.alloc() : memref<144xi32, 2 : i32>
            air.execute_terminator %m : memref<144xi32, 2 : i32>
          }
          %y = air.channel.get async [%u0] @Y[%tx, %ty] (%q[] [] []) {id = 91 : i32} : (memref<144xi32, 2 : i32>)
          %ky = air.execute [%y] {
            func.call @kernel2(%q) : (memref<144xi32, 2 : i32>) -> ()
          }
        }
      }
    }
    return
  }
}
