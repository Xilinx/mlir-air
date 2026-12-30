// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// Buffers pinned to memtile columns (air.memtile_col): A and B to column 0,
// C to column 1. B does not fit beside A and goes elsewhere, but only after
// every pinned buffer has had its own column: C keeps column 1.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: aie.buffer(%{{.*}}mem_tile_0_1) {{.*}} : memref<64xi32, 1 : i32>
// CHECK-DAG: aie.buffer(%{{.*}}mem_tile_1_1) {{.*}} : memref<48xi32, 1 : i32>
// CHECK-NOT: aie.buffer(%{{.*}}mem_tile_1_1) {{.*}} : memref<64xi32, 1 : i32>

module {
  air.channel @A [4]
  air.channel @B [4]
  air.channel @C [3]
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<48xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%ax=%arg0, %bx=%arg1, %cx=%arg2) : memref<64xi32>, memref<64xi32>, memref<48xi32> attributes {id = 1 : i32} {
      %k0 = arith.constant 0 : index
      %k1 = arith.constant 1 : index
      %k2 = arith.constant 2 : index
      %k3 = arith.constant 3 : index
      %pa0 = air.channel.put async @A[%k0] (%ax[0] [16] [1]) {id = 101 : i32} : (memref<64xi32>)
      %pa1 = air.channel.put async @A[%k1] (%ax[16] [16] [1]) {id = 102 : i32} : (memref<64xi32>)
      %pa2 = air.channel.put async @A[%k2] (%ax[32] [16] [1]) {id = 103 : i32} : (memref<64xi32>)
      %pa3 = air.channel.put async @A[%k3] (%ax[48] [16] [1]) {id = 104 : i32} : (memref<64xi32>)
      %pb0 = air.channel.put async @B[%k0] (%bx[0] [16] [1]) {id = 105 : i32} : (memref<64xi32>)
      %pb1 = air.channel.put async @B[%k1] (%bx[16] [16] [1]) {id = 106 : i32} : (memref<64xi32>)
      %pb2 = air.channel.put async @B[%k2] (%bx[32] [16] [1]) {id = 107 : i32} : (memref<64xi32>)
      %pb3 = air.channel.put async @B[%k3] (%bx[48] [16] [1]) {id = 108 : i32} : (memref<64xi32>)
      %pc0 = air.channel.put async @C[%k0] (%cx[0] [16] [1]) {id = 109 : i32} : (memref<48xi32>)
      %pc1 = air.channel.put async @C[%k1] (%cx[16] [16] [1]) {id = 110 : i32} : (memref<48xi32>)
      %pc2 = air.channel.put async @C[%k2] (%cx[32] [16] [1]) {id = 111 : i32} : (memref<48xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c2_0 = arith.constant 2 : index
        %c3_0 = arith.constant 3 : index
        %ta, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %ga0 = air.channel.get async [%ta] @A[%c0_0] (%a[0] [16] [1]) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
        %ga1 = air.channel.get async [%ta] @A[%c1_0] (%a[16] [16] [1]) {id = 11 : i32} : (memref<64xi32, 1 : i32>)
        %ga2 = air.channel.get async [%ta] @A[%c2_0] (%a[32] [16] [1]) {id = 12 : i32} : (memref<64xi32, 1 : i32>)
        %ga3 = air.channel.get async [%ta] @A[%c3_0] (%a[48] [16] [1]) {id = 13 : i32} : (memref<64xi32, 1 : i32>)
        %tb, %b = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 0 : i32} : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %gb0 = air.channel.get async [%tb] @B[%c0_0] (%b[0] [16] [1]) {id = 20 : i32} : (memref<64xi32, 1 : i32>)
        %gb1 = air.channel.get async [%tb] @B[%c1_0] (%b[16] [16] [1]) {id = 21 : i32} : (memref<64xi32, 1 : i32>)
        %gb2 = air.channel.get async [%tb] @B[%c2_0] (%b[32] [16] [1]) {id = 22 : i32} : (memref<64xi32, 1 : i32>)
        %gb3 = air.channel.get async [%tb] @B[%c3_0] (%b[48] [16] [1]) {id = 23 : i32} : (memref<64xi32, 1 : i32>)
        %tc, %c = air.execute -> (memref<48xi32, 1 : i32>) {
          %m = memref.alloc() {air.memtile_col = 1 : i32} : memref<48xi32, 1 : i32>
          air.execute_terminator %m : memref<48xi32, 1 : i32>
        }
        %gc0 = air.channel.get async [%tc] @C[%c0_0] (%c[0] [16] [1]) {id = 30 : i32} : (memref<48xi32, 1 : i32>)
        %gc1 = air.channel.get async [%tc] @C[%c1_0] (%c[16] [16] [1]) {id = 31 : i32} : (memref<48xi32, 1 : i32>)
        %gc2 = air.channel.get async [%tc] @C[%c2_0] (%c[32] [16] [1]) {id = 32 : i32} : (memref<48xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 50 : i32, x_loc = 1 : i64, y_loc = 2 : i64} {
        }
      }
    }
    return
  }
}
