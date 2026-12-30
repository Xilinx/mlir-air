// RUN: air-opt %s -split-input-file -air-to-aie-direct='device=npu2 output-elf=true' | FileCheck %s

// npu_core_stream ends: a core's stream port instead of its DMA, with no
// buffer descriptor or lock on the core's side; the kernel gets the port's
// number, as with air-to-aie.

// A core's output port drained into a memtile buffer.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.flow(%{{.*}}tile_0_2, Core : 0, %{{.*}}mem_tile_0_1, DMA :
// CHECK: aie.core(%{{.*}}tile_0_2)
// CHECK: func.call @produce(%{{.*}}, %c0_i32) : (memref<64xi32, 2>, i32) -> ()
// CHECK: func.func private @produce(memref<64xi32, 2>, i32)

module {
  air.channel @out [1, 1] {channel_type = "npu_core_stream"}
  air.channel @back [1]
  func.func private @produce(memref<64xi32, 2>, !air.stream)
  func.func @f(%arg0: memref<1024xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<1024xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %1 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 4 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %async_token, %results = air.execute -> (memref<1024xi32, 1>) {
          %alloc = memref.alloc() {air.memtile_col = 0 : i32} : memref<1024xi32, 1>
          air.execute_terminator %alloc : memref<1024xi32, 1>
        } {id = 1 : i32}
        %c0_0 = arith.constant 0 : index
        %3 = air.channel.get async [%async_token]  @out[%c0_0, %c0_0] (%results[] [] []) {id = 1 : i32} : (memref<1024xi32, 1>)
        %4 = air.channel.put async [%3]  @back[] (%results[] [] []) {id = 2 : i32} : (memref<1024xi32, 1>)
        %c1_1 = arith.constant 1 : index
        %5 = air.herd @h async  tile (%arg2, %arg3) in (%arg4=%c1_1, %arg5=%c1_1) attributes {id = 1 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token_3, %results_4 = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          } {id = 2 : i32}
          %6 = air.channel.stream_put @out[%arg2, %arg3] {id = 3 : i32} : !air.stream
          %async_token_5 = air.execute [%async_token_3] {
            func.call @produce(%results_4, %6) : (memref<64xi32, 2>, !air.stream) -> ()
          } {id = 3 : i32}
          %async_token_6 = air.execute [%async_token_5] {
            memref.dealloc %results_4 : memref<64xi32, 2>
          } {id = 4 : i32}
        }
        %async_token_2 = air.execute [%4] {
          memref.dealloc %results : memref<1024xi32, 1>
        } {id = 5 : i32}
      }
      %2 = air.channel.get async  @back[] (%arg1[%c0] [%c1024] [%c1]) {id = 3 : i32} : (memref<1024xi32>)
    }
    return
  }
}

// -----

// One channel's handle taken twice on a core: one port, one flow.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: aie.flow(%{{.*}}, DMA : 0, %{{.*}}tile_0_2, Core : 0)
// CHECK-NOT: aie.flow(
// CHECK: func.call @k(%c0_i32{{.*}}) : (i32) -> ()
// CHECK: func.call @k(%c0_i32{{.*}}) : (i32) -> ()

module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream", core_port = 0 : i64}
  func.func private @k(!air.stream)
  func.func @f(%arg0: memref<1024xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<1024xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c512 = arith.constant 512 : index
      %1 = air.channel.put async  @a[%c0, %c0] (%arg1[%c0] [%c512] [%c1]) {id = 1 : i32} : (memref<1024xi32>)
      %2 = air.channel.put async [%1]  @a[%c0, %c0] (%arg1[%c512] [%c512] [%c1]) {id = 2 : i32} : (memref<1024xi32>)
      %3 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 4 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %4 = air.herd @h async  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c1_0) attributes {id = 1 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %5 = air.channel.stream_get @a[%arg2, %arg3] {id = 3 : i32} : !air.stream
          %async_token = air.execute {
            func.call @k(%5) : (!air.stream) -> ()
          } {id = 1 : i32}
          %6 = air.channel.stream_get @a[%arg2, %arg3] {id = 4 : i32} : !air.stream
          %async_token_1 = air.execute {
            func.call @k(%6) : (!air.stream) -> ()
          } {id = 2 : i32}
        }
      }
    }
    return
  }
}

// -----

// A function the module defines hands the handle on to the kernel: both
// take the port's number.
// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: func.call @wrap(%{{.*}}, %c0_i32) : (memref<64xi32>, i32) -> ()
// CHECK: func.func private @wrap(%{{.*}}: memref<64xi32>, %[[P:.*]]: i32)
// CHECK: call @consume(%{{.*}}, %[[P]]) : (memref<64xi32>, i32) -> ()
// CHECK: func.func private @consume(memref<64xi32>, i32)

module {
  air.channel @x [1, 1] {channel_type = "npu_core_stream"}
  func.func private @consume(memref<64xi32, 2>, !air.stream)
  func.func @wrap(%arg0: memref<64xi32, 2>, %arg1: !air.stream) {
    %async_token = air.execute {
      func.call @consume(%arg0, %arg1) : (memref<64xi32, 2>, !air.stream) -> ()
    } {id = 1 : i32}
    return
  }
  func.func @f(%arg0: memref<1024xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<1024xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %1 = air.channel.put async  @x[%c0, %c0] (%arg1[%c0] [%c1024] [%c1]) {id = 1 : i32} : (memref<1024xi32>)
      %2 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 4 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %3 = air.herd @h async  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c1_0) attributes {id = 1 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token, %results = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          } {id = 2 : i32}
          %4 = air.channel.stream_get @x[%arg2, %arg3] {id = 2 : i32} : !air.stream
          %async_token_1 = air.execute [%async_token] {
            func.call @wrap(%results, %4) : (memref<64xi32, 2>, !air.stream) -> ()
          } {id = 3 : i32}
          %async_token_2 = air.execute [%async_token_1] {
            memref.dealloc %results : memref<64xi32, 2>
          } {id = 4 : i32}
        }
      }
    }
    return
  }
}
