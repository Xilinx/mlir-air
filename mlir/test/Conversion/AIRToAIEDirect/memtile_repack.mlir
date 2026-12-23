// RUN: air-opt %s -air-to-aie-direct='device=npu2_1col' | FileCheck %s

// One memtile: a buffer filled by twenty BDs and sent on three channels, and
// one sent in five pieces. Placed a group at a time, the three single sends
// take the odd MM2S channels and leave the five-piece send the even pool,
// which the twenty fills have nearly used up; the channels are dealt out
// again over both groups, the largest ends first, so that both pools fit.

// CHECK-LABEL: aie.device(npu2_1col) @seg
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0,
// CHECK-COUNT-20: aie.dma_bd(%{{.*}} : memref<640xi32, 1 : i32> offset = {{[0-9]+}} len = 32)
// CHECK: aie.dma_start(MM2S, 1,
// CHECK-COUNT-5: aie.dma_bd(%{{.*}} : memref<64xi32, 1 : i32> offset = {{[0-9]+}} len = 8)

module {
  air.channel @A [1]
  air.channel @S0 [1, 1]
  air.channel @S1 [1, 1]
  air.channel @S2 [1, 1]
  air.channel @B [1]
  air.channel @DB [1, 1]
  func.func @f(%arg0: memref<640xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<640xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %c1h = arith.constant 1 : index
      %c32 = arith.constant 32 : index
      %ha = air.channel.put async @A[%c0] (%x[] [] []) {id = 1 : i32} : (memref<640xi32>)
      %hb = air.channel.put async @B[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %s = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 1 : i64, y_loc = 2 : i64, y_size = 4 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c32_0 = arith.constant 32 : index
        %ta, %a = air.execute -> (memref<640xi32, 1 : i32>) {
          %m = memref.alloc() : memref<640xi32, 1 : i32>
          air.execute_terminator %m : memref<640xi32, 1 : i32>
        }
        %tbb, %bb = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %co0 = arith.constant 0 : index
        %g0 = air.channel.get async [%ta] @A[%c0_0] (%a[%co0] [%c32_0] [%c1_0]) {id = 10 : i32} : (memref<640xi32, 1 : i32>)
        %co1 = arith.constant 32 : index
        %g1 = air.channel.get async [%g0] @A[%c0_0] (%a[%co1] [%c32_0] [%c1_0]) {id = 11 : i32} : (memref<640xi32, 1 : i32>)
        %co2 = arith.constant 64 : index
        %g2 = air.channel.get async [%g1] @A[%c0_0] (%a[%co2] [%c32_0] [%c1_0]) {id = 12 : i32} : (memref<640xi32, 1 : i32>)
        %co3 = arith.constant 96 : index
        %g3 = air.channel.get async [%g2] @A[%c0_0] (%a[%co3] [%c32_0] [%c1_0]) {id = 13 : i32} : (memref<640xi32, 1 : i32>)
        %co4 = arith.constant 128 : index
        %g4 = air.channel.get async [%g3] @A[%c0_0] (%a[%co4] [%c32_0] [%c1_0]) {id = 14 : i32} : (memref<640xi32, 1 : i32>)
        %co5 = arith.constant 160 : index
        %g5 = air.channel.get async [%g4] @A[%c0_0] (%a[%co5] [%c32_0] [%c1_0]) {id = 15 : i32} : (memref<640xi32, 1 : i32>)
        %co6 = arith.constant 192 : index
        %g6 = air.channel.get async [%g5] @A[%c0_0] (%a[%co6] [%c32_0] [%c1_0]) {id = 16 : i32} : (memref<640xi32, 1 : i32>)
        %co7 = arith.constant 224 : index
        %g7 = air.channel.get async [%g6] @A[%c0_0] (%a[%co7] [%c32_0] [%c1_0]) {id = 17 : i32} : (memref<640xi32, 1 : i32>)
        %co8 = arith.constant 256 : index
        %g8 = air.channel.get async [%g7] @A[%c0_0] (%a[%co8] [%c32_0] [%c1_0]) {id = 18 : i32} : (memref<640xi32, 1 : i32>)
        %co9 = arith.constant 288 : index
        %g9 = air.channel.get async [%g8] @A[%c0_0] (%a[%co9] [%c32_0] [%c1_0]) {id = 19 : i32} : (memref<640xi32, 1 : i32>)
        %co10 = arith.constant 320 : index
        %g10 = air.channel.get async [%g9] @A[%c0_0] (%a[%co10] [%c32_0] [%c1_0]) {id = 20 : i32} : (memref<640xi32, 1 : i32>)
        %co11 = arith.constant 352 : index
        %g11 = air.channel.get async [%g10] @A[%c0_0] (%a[%co11] [%c32_0] [%c1_0]) {id = 21 : i32} : (memref<640xi32, 1 : i32>)
        %co12 = arith.constant 384 : index
        %g12 = air.channel.get async [%g11] @A[%c0_0] (%a[%co12] [%c32_0] [%c1_0]) {id = 22 : i32} : (memref<640xi32, 1 : i32>)
        %co13 = arith.constant 416 : index
        %g13 = air.channel.get async [%g12] @A[%c0_0] (%a[%co13] [%c32_0] [%c1_0]) {id = 23 : i32} : (memref<640xi32, 1 : i32>)
        %co14 = arith.constant 448 : index
        %g14 = air.channel.get async [%g13] @A[%c0_0] (%a[%co14] [%c32_0] [%c1_0]) {id = 24 : i32} : (memref<640xi32, 1 : i32>)
        %co15 = arith.constant 480 : index
        %g15 = air.channel.get async [%g14] @A[%c0_0] (%a[%co15] [%c32_0] [%c1_0]) {id = 25 : i32} : (memref<640xi32, 1 : i32>)
        %co16 = arith.constant 512 : index
        %g16 = air.channel.get async [%g15] @A[%c0_0] (%a[%co16] [%c32_0] [%c1_0]) {id = 26 : i32} : (memref<640xi32, 1 : i32>)
        %co17 = arith.constant 544 : index
        %g17 = air.channel.get async [%g16] @A[%c0_0] (%a[%co17] [%c32_0] [%c1_0]) {id = 27 : i32} : (memref<640xi32, 1 : i32>)
        %co18 = arith.constant 576 : index
        %g18 = air.channel.get async [%g17] @A[%c0_0] (%a[%co18] [%c32_0] [%c1_0]) {id = 28 : i32} : (memref<640xi32, 1 : i32>)
        %co19 = arith.constant 608 : index
        %g19 = air.channel.get async [%g18] @A[%c0_0] (%a[%co19] [%c32_0] [%c1_0]) {id = 29 : i32} : (memref<640xi32, 1 : i32>)
        %p0 = air.channel.put async [%g19] @S0[%c0_0, %c0_0] (%a[%c0_0] [%c32_0] [%c1_0]) {id = 40 : i32} : (memref<640xi32, 1 : i32>)
        %p1 = air.channel.put async [%g19] @S1[%c0_0, %c0_0] (%a[%c0_0] [%c32_0] [%c1_0]) {id = 41 : i32} : (memref<640xi32, 1 : i32>)
        %p2 = air.channel.put async [%g19] @S2[%c0_0, %c0_0] (%a[%c0_0] [%c32_0] [%c1_0]) {id = 42 : i32} : (memref<640xi32, 1 : i32>)
        %gb = air.channel.get async [%tbb] @B[%c0_0] (%bb[] [] []) {id = 50 : i32} : (memref<64xi32, 1 : i32>)
        %co20 = arith.constant 0 : index
        %c8_0 = arith.constant 8 : index
        %pb0 = air.channel.put async [%gb] @DB[%c0_0, %c0_0] (%bb[%co20] [%c8_0] [%c1_0]) {id = 60 : i32} : (memref<64xi32, 1 : i32>)
        %co21 = arith.constant 8 : index
        %c8_1 = arith.constant 8 : index
        %pb1 = air.channel.put async [%pb0] @DB[%c0_0, %c0_0] (%bb[%co21] [%c8_1] [%c1_0]) {id = 61 : i32} : (memref<64xi32, 1 : i32>)
        %co22 = arith.constant 16 : index
        %c8_2 = arith.constant 8 : index
        %pb2 = air.channel.put async [%pb1] @DB[%c0_0, %c0_0] (%bb[%co22] [%c8_2] [%c1_0]) {id = 62 : i32} : (memref<64xi32, 1 : i32>)
        %co23 = arith.constant 24 : index
        %c8_3 = arith.constant 8 : index
        %pb3 = air.channel.put async [%pb2] @DB[%c0_0, %c0_0] (%bb[%co23] [%c8_3] [%c1_0]) {id = 63 : i32} : (memref<64xi32, 1 : i32>)
        %co24 = arith.constant 32 : index
        %c8_4 = arith.constant 8 : index
        %pb4 = air.channel.put async [%pb3] @DB[%c0_0, %c0_0] (%bb[%co24] [%c8_4] [%c1_0]) {id = 64 : i32} : (memref<64xi32, 1 : i32>)
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %q = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %u1, %r = air.execute -> (memref<8xi32, 2 : i32>) {
            %m = memref.alloc() : memref<8xi32, 2 : i32>
            air.execute_terminator %m : memref<8xi32, 2 : i32>
          }
          %k0 = air.channel.get async [%u0] @S0[%tx, %ty] (%q[] [] []) {id = 70 : i32} : (memref<32xi32, 2 : i32>)
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c5_h = arith.constant 5 : index
          %lp = scf.for %i = %c0_h to %c5_h step %c1_h iter_args(%tk = %u1) -> (!air.async.token) {
            %gg = air.channel.get async [%tk] @DB[%tx, %ty] (%r[] [] []) {id = 71 : i32} : (memref<8xi32, 2 : i32>)
            scf.yield %gg : !air.async.token
          }
        }
        %h1 = air.herd @h1 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 4 : i32, x_loc = 0 : i64, y_loc = 3 : i64} {
          %u0, %q = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %k1 = air.channel.get async [%u0] @S1[%tx, %ty] (%q[] [] []) {id = 72 : i32} : (memref<32xi32, 2 : i32>)
        }
        %h2 = air.herd @h2 async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 5 : i32, x_loc = 0 : i64, y_loc = 4 : i64} {
          %u0, %q = air.execute -> (memref<32xi32, 2 : i32>) {
            %m = memref.alloc() : memref<32xi32, 2 : i32>
            air.execute_terminator %m : memref<32xi32, 2 : i32>
          }
          %k2 = air.channel.get async [%u0] @S2[%tx, %ty] (%q[] [] []) {id = 73 : i32} : (memref<32xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
