// RUN: air-opt %s -air-to-aie-direct='device=npu2 trace-size=65536 trace-offset=4096' | FileCheck %s
// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s --check-prefix=NOTRACE
// RUN: air-opt %s -air-to-aie-direct='device=npu2 trace-size=65536 trace-tiles=0:2' | FileCheck %s --check-prefix=TILES

// Tracing: the core and the memtile each send their trace, packet routed,
// to shim DMA S2MM 1 of their column, which no transfer takes; the runtime
// sequence configures the traced tiles and points that channel at the trace
// buffer, past `trace-offset` bytes of the third argument.

// NOTRACE-DAG: aie.shim_dma_allocation @air_Out_0(%{{.*}}, S2MM, 0)
// NOTRACE-DAG: aie.shim_dma_allocation @air_Out2_0(%{{.*}}, S2MM, 1)
// NOTRACE-NOT: aie.packet_flow

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[SHIM:.*]] = aie.tile(0, 0)
// CHECK-DAG: %[[SHIM1:.*]] = aie.tile(1, 0)
// CHECK-DAG: %[[MEM:.*]] = aie.tile(0, 1)
// CHECK-DAG: %[[CORE:.*]] = aie.tile(0, 2)
// CHECK-DAG: aie.shim_dma_allocation @air_Out_0(%[[SHIM]], S2MM, 0)
// CHECK-DAG: aie.shim_dma_allocation @air_Out2_0(%[[SHIM1]], S2MM, 0)
// CHECK: aie.runtime_sequence @f(
// The memtile's trace (packet type 3), then the core's, each queued on that
// channel with a shim BD from 15 down over the column's 8 KiB, from byte 4096.
// CHECK: aiex.npu.write32({{.*}}) {column = 0 : i32, row = 1 : i32}
// CHECK: aiex.npu.writebd {bd_id = 15 : i32, buffer_length = 2048 : i32, buffer_offset = 4096 : i32, column = 0 : i32
// CHECK-SAME: enable_packet = 1 : i32
// CHECK-SAME: packet_id = [[MID:[0-9]+]] : i32, packet_type = 3 : i32
// CHECK: aiex.npu.address_patch({{.*}}) {addr = 119268 : ui32, arg_idx = 2 : i32}
// CHECK: aiex.npu.write32({{.*}}) {column = 0 : i32, row = 2 : i32}
// CHECK: aiex.npu.writebd {bd_id = 14 : i32
// CHECK-SAME: packet_id = [[CID:[0-9]+]] : i32, packet_type = 0 : i32
// CHECK: aiex.dma_configure_task_for @air_In_0
// CHECK: aie.packet_flow([[MID]]) {
// CHECK-NEXT: aie.packet_source<%[[MEM]], Trace : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], DMA : 1>
// CHECK: aie.packet_flow([[CID]]) {
// CHECK-NEXT: aie.packet_source<%[[CORE]], Trace : 0>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], DMA : 1>

// Only the listed core is traced.
// TILES: aie.packet_flow(
// TILES-NEXT: aie.packet_source<%{{.*}}, Trace : 0>
// TILES-NOT: aie.packet_flow(

module {
  air.channel @In [1]
  air.channel @ToCore [1, 1]
  air.channel @FromCore [1, 1]
  air.channel @Out [1]
  air.channel @Out2 [1]
  func.func private @kernel(memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) attributes {link_with = "kernel.o", llvm.emit_c_interface}
  func.func @f(%arg0: memref<64xi32>, %arg1: memref<64xi32>, %arg2: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %z=%arg2) : memref<64xi32>, memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %c0 = arith.constant 0 : index
      %1 = air.channel.put async @In[%c0] (%x[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = air.channel.get async @Out[%c0] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %22 = air.channel.get async @Out2[%c0] (%z[] [] []) {id = 9 : i32} : (memref<64xi32>)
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
        %77 = air.channel.put async [%7] @Out2[%c0_0] (%b[] [] []) {id = 10 : i32} : (memref<64xi32, 1 : i32>)
        %8 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, link_with = "kernel.o", x_loc = 0 : i64, y_loc = 2 : i64} {
          %u0, %p = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %u1, %q = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %9 = air.channel.get async [%u0] @ToCore[%tx, %ty] (%p[] [] []) {id = 7 : i32} : (memref<64xi32, 2 : i32>)
          %u2 = air.execute [%9, %u1] {
            func.call @kernel(%p, %q) : (memref<64xi32, 2 : i32>, memref<64xi32, 2 : i32>) -> ()
          }
          %10 = air.channel.put async [%u2] @FromCore[%tx, %ty] (%q[] [] []) {id = 8 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
