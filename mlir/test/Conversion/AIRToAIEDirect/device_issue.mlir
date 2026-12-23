// RUN: air-opt %s -air-to-aie-direct='device=npu2' | FileCheck %s

// L3 sends a core starts (air.channel.issue), at an offset it computes. The
// core sends control packets to the shim tile: it reads the BD's address,
// adds its offset, writes it back and queues the BD. The host writes each
// BD, pinned to a BD id the core knows, arms the core with a lock, and waits
// for each start's token.

// CHECK-LABEL: aie.device(npu2) @seg
// CHECK: %[[SHIM:.*]] = aie.tile({{[0-9]+}}, 0) {controller_id = #aie.packet_info<pkt_id = [[CTRL:[0-9]+]]>}
// CHECK: %[[ARM:.*]] = aie.lock(%{{.*}}tile_0_2, {{[0-9]+}}) {init = 0 : i32, sym_name = "__air_device_issue_lock_0_2"}
// CHECK: aie.mem(%{{.*}}tile_0_2)
// CHECK: aie.dma_bd(%__air_issue_ctrl_out_0_2 : memref<4xi32, 2 : i32> offset = 0 len = 2)
// CHECK: aie.dma_bd(%__air_issue_ctrl_out_0_2 : memref<4xi32, 2 : i32> offset = 0 len = 4)
// CHECK: aie.dma_bd(%__air_issue_ctrl_out_0_2 : memref<4xi32, 2 : i32> offset = 0 len = 3)
// CHECK: aie.dma_bd(%__air_issue_ctrl_in_0_2 : memref<2xi32, 2 : i32> offset = 0 len = 2)
// CHECK: aie.core(%{{.*}}tile_0_2)
// CHECK: aie.use_lock(%[[ARM]], AcquireGreaterEqual
// CHECK: memref.store {{.*}} {air.device_issue = 1 : i64}
// CHECK: aie.use_lock(%[[ARM]], AcquireGreaterEqual
// CHECK: memref.store {{.*}} {air.device_issue = 2 : i64}
// CHECK: aie.packet_flow
// CHECK-NEXT: aie.packet_source<%{{.*}}tile_0_2, DMA : [[OUT:[0-9]+]]>
// CHECK-NEXT: aie.packet_dest<%[[SHIM]], TileControl : 0>
// CHECK: aie.packet_flow
// CHECK-NEXT: aie.packet_source<%[[SHIM]], TileControl : 0>
// CHECK-NEXT: aie.packet_dest<%{{.*}}tile_0_2, DMA : [[IN:[0-9]+]]>
// CHECK: aie.runtime_sequence @f(
// CHECK: %[[T1:.*]] = aiex.dma_configure_task_for @air_Wexp {
// CHECK-NEXT: aie.dma_bd(%arg0 {{.*}} {bd_id = 15 : i32}
// CHECK: } {issue_token = true}
// CHECK-NOT: aiex.dma_start_task(%[[T1]])
// CHECK: %[[T2:.*]] = aiex.dma_configure_task_for @air_Wexp {
// CHECK-NEXT: aie.dma_bd(%arg0 {{.*}} {bd_id = 14 : i32}
// CHECK: aiex.npu.maskwrite32
// CHECK: aiex.set_lock(%[[ARM]], %c2_i32)
// CHECK: aiex.npu.sync
// CHECK: aiex.dma_free_task(%[[T1]])
// CHECK: aiex.npu.sync
// CHECK: aiex.dma_free_task(%[[T2]])

module {
  air.channel @IdxIn []
  air.channel @Wexp []
  air.channel @YOut []
  func.func @f(%arg0: memref<8x256xi32>, %arg1: memref<16xi32>, %arg2: memref<2x256xi32>) {
    %c1 = arith.constant 1 : index
    %0 = air.launch async (%arg3, %arg4) in (%arg5=%c1, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : memref<8x256xi32>, memref<16xi32>, memref<2x256xi32> attributes {id = 1 : i32} {
      %1 = air.channel.put async  @IdxIn[] (%arg8[] [] []) {id = 1 : i32} : (memref<16xi32>)
      %2 = air.channel.put async  @Wexp[] (%arg7[0, 0] [1, 256] [256, 1]) {air.device_issue = 1 : i64, id = 2 : i32} : (memref<8x256xi32>)
      %3 = air.channel.put async [%2]  @Wexp[] (%arg7[0, 0] [1, 256] [256, 1]) {air.device_issue = 2 : i64, id = 3 : i32} : (memref<8x256xi32>)
      %6 = air.channel.get async  @YOut[] (%arg9[] [] []) {id = 6 : i32} : (memref<2x256xi32>)
      %7 = air.segment @seg async  attributes {id = 2 : i32, x_loc = 0 : i64, x_size = 8 : i64, y_loc = 2 : i64, y_size = 6 : i64} {
        %c1_0 = arith.constant 1 : index
        %8 = air.herd @router async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64} {
          %c256_i64 = arith.constant 256 : i64
          %c3 = arith.constant 3 : index
          %c2 = arith.constant 2 : index
          %c1_1 = arith.constant 1 : index
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<16xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<16xi32, 2 : i32>
            air.execute_terminator %alloc : memref<16xi32, 2 : i32>
          }
          %10 = air.channel.get async [%async_token]  @IdxIn[] (%results[] [] []) {id = 7 : i32} : (memref<16xi32, 2 : i32>)
          %async_token_2, %results_3 = air.execute [%10] -> (i32) {
            %23 = memref.load %results[%c0] : memref<16xi32, 2 : i32>
            air.execute_terminator %23 : i32
          }
          air.wait_all [%async_token_2] 
          %11 = arith.index_cast %results_3 : i32 to index
          %12 = arith.index_cast %11 : index to i64
          %13 = arith.muli %12, %c256_i64 : i64
          %async_token_4 = air.execute [%async_token_2] {
            air.channel.issue  @Wexp[] offset(%13 : i64) {issue_id = 1 : i64}
          }
          %async_token_5, %results_6 = air.execute [%10] -> (i32) {
            %23 = memref.load %results[%c1_1] : memref<16xi32, 2 : i32>
            air.execute_terminator %23 : i32
          }
          air.wait_all [%async_token_5] 
          %14 = arith.index_cast %results_6 : i32 to index
          %15 = arith.index_cast %14 : index to i64
          %16 = arith.muli %15, %c256_i64 : i64
          %async_token_7 = air.execute [%async_token_5] {
            air.channel.issue  @Wexp[] offset(%16 : i64) {issue_id = 2 : i64}
          }
          %async_token_13 = air.execute [%async_token_5, %async_token_2] {
            memref.dealloc %results : memref<16xi32, 2 : i32>
          }
        }
        %9 = air.herd @fwd async  tile (%arg10, %arg11) in (%arg12=%c1_0, %arg13=%c1_0) attributes {id = 4 : i32, x_loc = 1 : i64, y_loc = 2 : i64} {
          %c2 = arith.constant 2 : index
          %c16 = arith.constant 16 : index
          %c256 = arith.constant 256 : index
          %c0_i32 = arith.constant 0 : i32
          %c0 = arith.constant 0 : index
          %async_token, %results = air.execute -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %async_token_1, %results_2 = air.execute [%async_token] -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %async_token_3, %results_4 = air.execute [%async_token_1] -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %async_token_5, %results_6 = air.execute [%async_token_1] -> (memref<256xi32, 2 : i32>) {
            %alloc = memref.alloc() : memref<256xi32, 2 : i32>
            air.execute_terminator %alloc : memref<256xi32, 2 : i32>
          }
          %10 = air.wait_all async [%async_token_3, %async_token_5] 
          %11 = air.wait_all async [%async_token_3, %async_token_5] 
          %12:4 = scf.for %arg14 = %c0 to %c2 step %c2 iter_args(%arg15 = %11, %arg16 = %async_token_5, %arg17 = %10, %arg18 = %10) -> (!air.async.token, !air.async.token, !air.async.token, !air.async.token) {
            %13 = air.channel.get async [%arg15, %arg18]  @Wexp[] (%results_6[] [] []) {id = 8 : i32} : (memref<256xi32, 2 : i32>)
            %14 = scf.for %arg19 = %c0 to %c256 step %c16 iter_args(%arg20 = %13) -> (!air.async.token) {
              %async_token_11, %results_12 = air.execute [%arg20] -> (vector<16xi32>) {
                %20 = vector.transfer_read %results_6[%arg19], %c0_i32 {in_bounds = [true]} : memref<256xi32, 2 : i32>, vector<16xi32>
                air.execute_terminator %20 : vector<16xi32>
              }
              %async_token_13 = air.execute [%async_token_11] {
                vector.transfer_write %results_12, %results_4[%arg19] {in_bounds = [true]} : vector<16xi32>, memref<256xi32, 2 : i32>
              }
              scf.yield %async_token_13 : !air.async.token
            }
            %15 = air.channel.put async [%arg17, %arg15, %14]  @YOut[] (%results_4[] [] []) {id = 9 : i32} : (memref<256xi32, 2 : i32>)
            %16 = air.channel.get async [%arg17, %arg16, %13]  @Wexp[] (%results[] [] []) {id = 10 : i32} : (memref<256xi32, 2 : i32>)
            %17 = scf.for %arg19 = %c0 to %c256 step %c16 iter_args(%arg20 = %16) -> (!air.async.token) {
              %async_token_11, %results_12 = air.execute [%arg20] -> (vector<16xi32>) {
                %20 = vector.transfer_read %results[%arg19], %c0_i32 {in_bounds = [true]} : memref<256xi32, 2 : i32>, vector<16xi32>
                air.execute_terminator %20 : vector<16xi32>
              }
              %async_token_13 = air.execute [%async_token_11] {
                vector.transfer_write %results_12, %results_2[%arg19] {in_bounds = [true]} : vector<16xi32>, memref<256xi32, 2 : i32>
              }
              scf.yield %async_token_13 : !air.async.token
            }
            %18 = air.channel.put async [%15, %17]  @YOut[] (%results_2[] [] []) {id = 11 : i32} : (memref<256xi32, 2 : i32>)
            %19 = air.wait_all async [%16, %17] 
            scf.yield %15, %18, %18, %19 : !air.async.token, !air.async.token, !air.async.token, !air.async.token
          }
          %async_token_7 = air.execute [%12#1] {
            memref.dealloc %results_4 : memref<256xi32, 2 : i32>
          }
          %async_token_8 = air.execute [%12#1] {
            memref.dealloc %results_6 : memref<256xi32, 2 : i32>
          }
          %async_token_9 = air.execute [%12#1] {
            memref.dealloc %results_2 : memref<256xi32, 2 : i32>
          }
          %async_token_10 = air.execute [%12#1] {
            memref.dealloc %results : memref<256xi32, 2 : i32>
          }
        }
        air.wait_all [%8, %9]  {air.segment_end}
      }
    }
    return
  }
}
