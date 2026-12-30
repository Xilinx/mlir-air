// RUN: air-opt %s -air-to-aie-direct='device=npu3 output-elf=true' | FileCheck %s

// Two npu_core_stream channels from the host into one core's stream ports:
// @b on the port its channel pins (core_port 0), @a on the next free one.

// CHECK-LABEL: aie.device(npu3)
// CHECK-DAG: aie.flow(%{{.*}}, DMA : {{[0-9]+}}, %[[T:.*]], Core : 1)
// CHECK-DAG: aie.flow(%{{.*}}, DMA : {{[0-9]+}}, %[[T]], Core : 0)
// CHECK: func.call @consume(%{{.*}}, %c1_i32, %c0_i32) : (memref<64xi32, 2>, i32, i32) -> ()

module {
  air.channel @a [1, 1] {channel_type = "npu_core_stream"}
  air.channel @b [1, 1] {channel_type = "npu_core_stream", core_port = 0 : i64}
  func.func private @consume(memref<64xi32, 2>, !air.stream, !air.stream)
  func.func @f(%arg0: memref<1024xi32>) {
    %0 = air.launch async () in () args(%arg1=%arg0) : memref<1024xi32> attributes {id = 3 : i32} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      %1 = air.channel.put async  @a[%c0, %c0] (%arg1[%c0] [%c1024] [%c1]) {id = 1 : i32} : (memref<1024xi32>)
      %2 = air.channel.put async  @b[%c0, %c0] (%arg1[%c0] [%c1024] [%c1]) {id = 2 : i32} : (memref<1024xi32>)
      %3 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 4 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %4 = air.herd @h async  tile (%arg2, %arg3) in (%arg4=%c1_0, %arg5=%c1_0) attributes {id = 1 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %async_token, %results = air.execute -> (memref<64xi32, 2>) {
            %alloc = memref.alloc() : memref<64xi32, 2>
            air.execute_terminator %alloc : memref<64xi32, 2>
          } {id = 1 : i32}
          %5 = air.channel.stream_get @a[%arg2, %arg3] {id = 3 : i32} : !air.stream
          %6 = air.channel.stream_get @b[%arg2, %arg3] {id = 4 : i32} : !air.stream
          %async_token_1 = air.execute [%async_token] {
            func.call @consume(%results, %5, %6) : (memref<64xi32, 2>, !air.stream, !air.stream) -> ()
          } {id = 2 : i32}
          %async_token_2 = air.execute [%async_token_1] {
            memref.dealloc %results : memref<64xi32, 2>
          } {id = 3 : i32}
        }
      }
    }
    return
  }
}
