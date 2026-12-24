// RUN: air-opt %s -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s
// RUN: air-opt %s -air-to-aie-direct='device=npu3 output-elf=true' | FileCheck %s --check-prefix=AIE4

// A memtile channel's BDs with no short period: one receive into R, then
// fifteen of A and B in turn, 31 BDs, more than a channel's BD pool holds.
// In a full ELF they run as two finite tasks on the channel (R once, then
// A and B fifteen times), and the sequence reloads the device after each
// run from a copy without code, <name>_reset, as airrt-to-npu does.

// CHECK-LABEL: aie.device(npu2) @seg {
// CHECK: aie.memtile_dma
// CHECK: aie.dma_start(S2MM, 0, ^[[R:bb[0-9]+]], ^[[NEXT:bb[0-9]+]])
// CHECK: ^[[R]]:
// CHECK: aie.dma_bd(%{{.*}} : memref<128xi32, 1 : i32> offset = 0 len = 128)
// CHECK: aie.next_bd ^[[END:bb[0-9]+]]
// CHECK: ^[[NEXT]]:
// CHECK: aie.dma_start(S2MM, 0, ^{{.*}}, ^{{.*}}, repeat_count = 14)
// CHECK: aie.runtime_sequence @seg_sequence(
// CHECK: aiex.npu.load_pdi {device_ref = @seg_reset}
// CHECK-NEXT: }
// CHECK-LABEL: aie.device(npu2) @seg_reset {
// CHECK-NOT: aie.runtime_sequence
// CHECK: aie.core(
// CHECK-NEXT: aie.end

// An AIE4 device is not reloaded between runs, which these tasks rely on.
// AIE4: air.direct_unsupported = "AIE4 device reset between runs

module {
  air.channel @In [1]
  air.channel @S0 [1, 1]
  air.channel @S1 [1, 1]
  func.func @f(%arg0: memref<2048xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0) : memref<2048xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<2048xi32>)
      %2 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c0_0 = arith.constant 0 : index
        %c1_0 = arith.constant 1 : index
        %c15 = arith.constant 15 : index
        %tr, %r = air.execute -> (memref<128xi32, 1 : i32>) {
          %m = memref.alloc() : memref<128xi32, 1 : i32>
          air.execute_terminator %m : memref<128xi32, 1 : i32>
        }
        %ta, %a = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %tb, %bb = air.execute -> (memref<64xi32, 1 : i32>) {
          %m = memref.alloc() : memref<64xi32, 1 : i32>
          air.execute_terminator %m : memref<64xi32, 1 : i32>
        }
        %3 = air.channel.get async [%tr] @In[%c0_0] (%r[] [] []) {id = 2 : i32} : (memref<128xi32, 1 : i32>)
        %4 = air.channel.put async [%3] @S0[%c0_0, %c0_0] (%r[] [] []) {id = 3 : i32} : (memref<128xi32, 1 : i32>)
        %t = air.wait_all async [%ta, %tb, %3]
        %5 = scf.for %i = %c0_0 to %c15 step %c1_0 iter_args(%tk = %t) -> (!air.async.token) {
          %6 = air.channel.get async [%tk] @In[%c0_0] (%a[] [] []) {id = 4 : i32} : (memref<64xi32, 1 : i32>)
          %7 = air.channel.put async [%6] @S1[%c0_0, %c0_0] (%a[] [] []) {id = 5 : i32} : (memref<64xi32, 1 : i32>)
          %8 = air.channel.get async [%6] @In[%c0_0] (%bb[] [] []) {id = 6 : i32} : (memref<64xi32, 1 : i32>)
          %9 = air.channel.put async [%8, %7] @S1[%c0_0, %c0_0] (%bb[] [] []) {id = 7 : i32} : (memref<64xi32, 1 : i32>)
          scf.yield %9 : !air.async.token
        }
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<128xi32, 2 : i32>) {
            %m = memref.alloc() : memref<128xi32, 2 : i32>
            air.execute_terminator %m : memref<128xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %g = air.channel.get async [%u0] @S0[%tx, %ty] (%p[] [] []) {id = 8 : i32} : (memref<128xi32, 2 : i32>)
          %c0_h = arith.constant 0 : index
          %c1_h = arith.constant 1 : index
          %c30_h = arith.constant 30 : index
          %lp = scf.for %j = %c0_h to %c30_h step %c1_h iter_args(%tk = %u1) -> (!air.async.token) {
            %gg = air.channel.get async [%tk] @S1[%tx, %ty] (%q[] [] []) {id = 9 : i32} : (memref<64xi32, 2 : i32>)
            scf.yield %gg : !air.async.token
          }
        }
      }
    }
    return
  }
}
