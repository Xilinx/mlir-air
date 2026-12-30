// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// An npu_mmio channel: the host sends a constant, which the core's buffer
// starts with; the receive takes no lock and nothing moves at run time.

// CHECK-LABEL: aie.device(npu2)
// CHECK: aie.buffer(%{{.*}}tile_0_2) {{.*}} : memref<64xi32, 2 : i32> = dense<42>
// CHECK-NOT: memref.global
// CHECK-NOT: @air_c_mmio

module {
  memref.global "private" @const_data : memref<64xi32> = dense<42>
  air.channel @a_in [1]
  air.channel @c_mmio [1] {channel_type = "npu_mmio"}
  air.channel @o_out [1]
  func.func @mmio_add(%arg0: memref<64xi32>, %arg1: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1) args(%arg6=%arg0, %arg7=%arg1) : memref<64xi32>, memref<64xi32> attributes {id = 1 : i32} {
      %1 = air.channel.put async  @a_in[] (%arg6[] [] []) {id = 1 : i32} : (memref<64xi32>)
      %2 = memref.get_global @const_data : memref<64xi32>
      %3 = air.channel.put async  @c_mmio[] (%2[] [] []) {id = 2 : i32} : (memref<64xi32>)
      %4 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %6 = air.herd @h async  tile (%arg8, %arg9) in (%arg10=%c1_0, %arg11=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c1_1 = arith.constant 1 : index
          %c64 = arith.constant 64 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<64xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %alloc : memref<64xi32, 2 : i32>
          }
          %async_token_2, %results_3 = air.execute -> (memref<64xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %alloc : memref<64xi32, 2 : i32>
          }
          %async_token_4, %results_5 = air.execute -> (memref<64xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<64xi32, 2 : i32>
            air.execute_terminator %alloc : memref<64xi32, 2 : i32>
          }
          %7 = air.channel.get async [%async_token]  @a_in[] (%results[] [] []) {id = 3 : i32} : (memref<64xi32, 2 : i32>)
          %8 = air.channel.get async [%async_token_2]  @c_mmio[] (%results_3[] [] []) {id = 4 : i32} : (memref<64xi32, 2 : i32>)
          %9 = air.wait_all async [%async_token_4, %7, %8] 
          %10 = scf.for %arg12 = %c0 to %c64 step %c1_1 iter_args(%arg13 = %9) -> (!air.async.token) {
            %async_token_9, %results_10 = air.execute [%arg13] -> (i32) {
              %13 = memref.load %results[%arg12] : memref<64xi32, 2 : i32>
              air.execute_terminator %13 : i32
            }
            %async_token_11, %results_12 = air.execute [%arg13] -> (i32) {
              %13 = memref.load %results_3[%arg12] : memref<64xi32, 2 : i32>
              air.execute_terminator %13 : i32
            }
            air.wait_all [%async_token_9] 
            air.wait_all [%async_token_11] 
            %12 = arith.addi %results_10, %results_12 : i32
            %async_token_13 = air.execute [%arg13] {
              memref.store %12, %results_5[%arg12] : memref<64xi32, 2 : i32>
            }
            scf.yield %async_token_13 : !air.async.token
          }
          %11 = air.channel.put async [%10]  @o_out[] (%results_5[] [] []) {id = 5 : i32} : (memref<64xi32, 2 : i32>)
          %async_token_6 = air.execute [%10] {
            memref.dealloc %results : memref<64xi32, 2 : i32>
          }
          %async_token_7 = air.execute [%10] {
            memref.dealloc %results_3 : memref<64xi32, 2 : i32>
          }
          %async_token_8 = air.execute [%11] {
            memref.dealloc %results_5 : memref<64xi32, 2 : i32>
          }
        }
        air.wait_all [%6]  {air.segment_end}
      }
      %5 = air.channel.get async  @o_out[] (%arg7[] [] []) {id = 6 : i32} : (memref<64xi32>)
    }
    return
  }
}
