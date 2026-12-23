// RUN: air-opt %s -split-input-file -air-to-aie-direct='device=npu2' | FileCheck %s

// Transfers a core starts on chip (air.channel.issue): the descriptor is
// written once by the runtime sequence, at a fixed BD and buffer address;
// the core waits until then, patches the address word with its offset and
// queues the BD through control packets to the tile's TileControl port.

// A receive into the core's own buffer, from the top of its memory.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[T:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[READY:.*]] = aie.lock(%[[T]], {{.*}}) {init = 0 : i32, sym_name = "__air_issue_ready_0_2"}
// CHECK-DAG: %[[B:.*]] = aie.buffer(%[[T]]) {address = 65280 : i32, {{.*}}} : memref<64xi32, 2 : i32>
// CHECK: aie.core(%[[T]])
// CHECK: aie.use_lock(%[[READY]], AcquireGreaterEqual
// The BD's address word: 16-byte units of the buffer at 65280, plus the
// offset of 64 elements; then the BD queued on S2MM 0.
// CHECK: arith.constant 16896480 : i32
// CHECK: arith.constant 15 : i32
// CHECK: aie.packet_flow(
// CHECK-NEXT: aie.packet_source<%[[T]], DMA : 1>
// CHECK-NEXT: aie.packet_dest<%[[T]], TileControl : 0>
// CHECK: aie.runtime_sequence @l1(
// CHECK: aiex.dma_configure_task(%[[T]], S2MM, 0) {
// CHECK: aie.dma_bd(%[[B]] : memref<64xi32, 2 : i32> offset = 0 len = 64) {bd_id = 15 : i32}
// CHECK: aiex.set_lock(%[[READY]],
// CHECK: aiex.dma_configure_task_for @air_W {

// -----

// A memtile send: the buffer at the top of the memtile, the BD the highest
// of the channel's pool, counted against the buffer's one fill.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK-DAG: %[[M:.*]] = aie.tile(0, 1)
// CHECK-DAG: %[[T:.*]] = aie.tile(0, 2)
// CHECK-DAG: %[[B:.*]] = aie.buffer(%[[M]]) {address = 523264 : i32, {{.*}}} : memref<256xi32, 1 : i32>
// CHECK-DAG: %[[PROD:.*]] = aie.lock(%[[M]], {{.*}}) {init = 1 : i32}
// CHECK-DAG: %[[CONS:.*]] = aie.lock(%[[M]], {{.*}}) {init = 0 : i32}
// CHECK: aie.memtile_dma(%[[M]])
// CHECK: aie.dma_start(S2MM
// CHECK-NOT: aie.dma_start(MM2S
// CHECK: aie.end
// CHECK: aie.core(%[[T]])
// CHECK: arith.constant 47 : i32
// CHECK: aie.packet_dest<%[[M]], TileControl : 0>
// CHECK: aie.runtime_sequence @l2(
// CHECK: aiex.dma_configure_task(%[[M]], MM2S, 1) {
// CHECK: aie.use_lock(%[[CONS]], AcquireGreaterEqual
// CHECK: aie.dma_bd(%[[B]] : memref<256xi32, 1 : i32> offset = 0 len = 64) {bd_id = 47 : i32}
// CHECK: aie.use_lock(%[[PROD]], Release

module {
  air.channel @W []
  air.channel @Y []
  func.func @l1(%arg0: memref<256xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<256xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %1 = air.channel.put async @W[] (%x[] [] []) {id = 1 : i32} : (memref<256xi32>)
      %2 = air.channel.get async @Y[] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %4 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %off = arith.constant 64 : i64
          %t0, %b = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %t1 = air.execute [%t0] {
            air.channel.issue @W[] offset(%off : i64) {issue_id = 7 : i64}
          }
          %5 = air.channel.get async [%t1] @W[] (%b[] [] []) {air.device_issue = 7 : i64, id = 3 : i32} : (memref<64xi32, 2 : i32>)
          %6 = air.channel.put async [%5] @Y[] (%b[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}

// -----

module {
  air.channel @WIn []
  air.channel @Row []
  air.channel @Y []
  func.func @l2(%arg0: memref<256xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%l0, %l1) in (%l2=%c1, %l3=%c1) args(%x=%arg0, %y=%arg1) : memref<256xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %1 = air.channel.put async @WIn[] (%x[] [] []) {id = 1 : i32} : (memref<256xi32>)
      %2 = air.channel.get async @Y[] (%y[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %3 = air.segment @seg async attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %c0_0 = arith.constant 0 : index
        %c64_0 = arith.constant 64 : index
        %ta, %a = air.execute -> (memref<256xi32, 1 : i32>) {
          %m = memref.alloc() : memref<256xi32, 1 : i32>
          air.execute_terminator %m : memref<256xi32, 1 : i32>
        }
        %5 = air.channel.get async [%ta] @WIn[] (%a[] [] []) {id = 3 : i32} : (memref<256xi32, 1 : i32>)
        %6 = air.channel.put async [%5] @Row[] (%a[%c0_0] [%c64_0] [%c1_0]) {air.device_issue = 2 : i64, id = 4 : i32} : (memref<256xi32, 1 : i32>)
        %7 = air.herd @h async tile (%tx, %ty) in (%sx=%c1_0, %sy=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %off = arith.constant 128 : i64
          %t0, %b = air.execute -> (memref<64xi32, 2 : i32>) {
            %m = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %m : memref<64xi32, 2 : i32>
          }
          %t1 = air.execute [%t0] {
            air.channel.issue @Row[] offset(%off : i64) {issue_id = 2 : i64}
          }
          %8 = air.channel.get async [%t1] @Row[] (%b[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
          %9 = air.channel.put async [%8] @Y[] (%b[] [] []) {id = 6 : i32} : (memref<64xi32, 2 : i32>)
        }
      }
    }
    return
  }
}
