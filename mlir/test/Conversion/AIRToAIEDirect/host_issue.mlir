// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s
// RUN: air-opt %s -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s --check-prefix=ELF

// A host transfer the host starts with a length it knows at run time
// (air.channel.issue in the segment, at most 4 units of 64 words): its BD
// waits unstarted at a pinned id; a free shim MM2S streams, from a table the
// host passes last, the entry for this length, whose control packets write
// the BD's length word and queue it. The host waits for its token.

// CHECK: module attributes {air.ctrl_bounds = array<i64: 2, 1, 0, 4>, air.ctrl_table = array<i32: 1, 16896480, 64, 1, -2130587116, -2147483633, 1, 16896480, 128,
// CHECK: %[[SHIM:.*]] = aie.tile(0, 0) {controller_id = #aie.packet_info<pkt_id = 15>}
// CHECK: aie.packet_flow(1) {
// CHECK-NEXT: aie.packet_source<%[[SHIM]], DMA : 1>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], TileControl : 0>
// CHECK: aie.shim_dma_allocation @__air_ctrltab_2(%[[SHIM]], MM2S, 1)
// CHECK: aie.runtime_sequence @l3(%[[X:.*]]: memref<256xi32>, %{{.*}}: memref<256xi32>, %[[N:.*]]: i32, %[[TAB:.*]]: memref<24xi32>)
// CHECK: %[[T:.*]] = aiex.dma_configure_task_for @air_XIn {
// CHECK: aie.dma_bd(%[[X]] : {{.*}}) {bd_id = 15 : i32}
// CHECK-NOT: aiex.dma_start_task(%[[T]])
// CHECK: aiex.npu.maskwrite32(
// CHECK: %[[W:.*]] = arith.extsi %[[N]] : i32 to i64
// CHECK: %[[C:.*]] = aiex.dma_configure_task_for @__air_ctrltab_2 {
// CHECK: aie.dma_bd(%[[TAB]] : memref<24xi32> offset = %{{.*}} len = 6
// CHECK: aiex.dma_start_task(%[[C]])
// CHECK: aiex.npu.sync(
// CHECK: aiex.dma_free_task(%[[T]])

// In a full ELF, the entry's offset is a parameter the host computes from
// the argument: 6 * n - 6.
// ELF: aiex.scratchpad_parameter @__air_param_argoff_2_x6_m6 : i32
// ELF: aie.dma_bd(%{{.*}} : memref<24xi32> offset = 0 len = 6 sizes = [6] strides = [1]) {offset_parameter = @__air_param_argoff_2_x6_m6}

module {
  air.channel @XIn []
  air.channel @YOut []
  func.func @l3(%arg0: memref<256xi32>, %arg1: memref<256xi32>, %arg2: i32) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1, %n=%arg2) : memref<256xi32>, memref<256xi32>, i32 attributes {air.host_issue_lengths, id = 1 : i32} {
      %1 = air.channel.put async @XIn[] (%x[] [] []) {air.device_issue = 2 : i64, id = 1 : i32} : (memref<256xi32>)
      %2 = air.segment @seg async args(%sn=%n) : i32 attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %len = arith.index_cast %sn : i32 to index
        air.channel.issue @XIn[] length(%len) {air.length_bound = 4 : i64, issue_id = 2 : i64}
        %h = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %t0, %b = air.execute -> (memref<256xi32, 2 : i32>) {
            %m = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %m : memref<256xi32, 2 : i32>
          }
          %5 = air.channel.get async [%t0] @XIn[] (%b[] [] []) {id = 3 : i32} : (memref<256xi32, 2 : i32>)
          %6 = air.channel.put async [%5] @YOut[] (%b[] [] []) {id = 4 : i32} : (memref<256xi32, 2 : i32>)
        }
      }
      %3 = air.channel.get async @YOut[] (%y[] [] []) {id = 5 : i32} : (memref<256xi32>)
    }
    return
  }
}
