"builtin.module"() ({
  "aie.device"() <{device = 8 : i32, sym_name = "seg"}> ({
    %0 = "aie.tile"() <{col = 0 : i32, row = 0 : i32}> : () -> index
    %1 = "aie.tile"() <{col = 0 : i32, row = 1 : i32}> : () -> index
    %2 = "aie.lock"(%1) <{init = 1 : i32, lockID = 0 : i32}> : (index) -> index
    %3 = "aie.lock"(%1) <{init = 0 : i32, lockID = 1 : i32}> : (index) -> index
    %4 = "aie.buffer"(%1) <{aligned = true, sym_name = "buf0"}> : (index) -> memref<32xi32, 1>
    %5 = "aie.memtile_dma"(%1) ({
      %8 = "arith.constant"() <{value = 1 : i32}> : () -> i32
      %9 = "aie.dma_start"()[^bb1, ^bb3] <{channel = 0 : i32, channel_dir = 1 : i32, pad_value = 7 : i32, repeat_count = 0 : i32}> : () -> i1
    ^bb1:  // 2 preds: ^bb0, ^bb1
      "aie.use_lock"(%3, %8) <{action = 2 : i32}> : (index, i32) -> ()
      "aie.dma_bd"(%4) <{operandSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, pad_dimensions = #aie<bd_pad_layout_array[<const_pad_before = 0, const_pad_after = 32>]>, static_len = 64 : i32, static_offset = 0 : i32, static_sizes = array<i64: 32>, static_strides = array<i64: 1>}> : (memref<32xi32, 1>) -> ()
      "aie.use_lock"(%2, %8) <{action = 1 : i32}> : (index, i32) -> ()
      "aie.next_bd"()[^bb1] : () -> ()
    ^bb2:  // pred: ^bb3
      "aie.end"() : () -> ()
    ^bb3:  // pred: ^bb0
      %10 = "aie.dma_start"()[^bb4, ^bb2] <{channel = 0 : i32, channel_dir = 0 : i32, repeat_count = 0 : i32}> : () -> i1
    ^bb4:  // 2 preds: ^bb3, ^bb4
      "aie.use_lock"(%2, %8) <{action = 2 : i32}> : (index, i32) -> ()
      "aie.dma_bd"(%4) <{operandSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, static_len = 32 : i32, static_offset = 0 : i32}> : (memref<32xi32, 1>) -> ()
      "aie.use_lock"(%3, %8) <{action = 1 : i32}> : (index, i32) -> ()
      "aie.next_bd"()[^bb4] : () -> ()
    }) : (index) -> index
    "aie.flow"(%0, %1) <{dest_bundle = 1 : i32, dest_channel = 0 : i32, source_bundle = 1 : i32, source_channel = 0 : i32}> : (index, index) -> ()
    "aie.flow"(%1, %0) <{dest_bundle = 1 : i32, dest_channel = 0 : i32, source_bundle = 1 : i32, source_channel = 0 : i32}> : (index, index) -> ()
    "aie.shim_dma_allocation"(%0) <{channel_dir = 0 : i32, channel_index = 0 : i64, plio = false, sym_name = "air_Out"}> : (index) -> ()
    "aie.shim_dma_allocation"(%0) <{channel_dir = 1 : i32, channel_index = 0 : i64, plio = false, sym_name = "air_In"}> : (index) -> ()
    "aie.runtime_sequence"() <{sym_name = "pad"}> ({
    ^bb0(%arg0: memref<32xi32>, %arg1: memref<64xi32>):
      %6 = "aiex.dma_configure_task_for"() <{alloc = @air_Out, issue_token = true}> ({
        "aie.dma_bd"(%arg1) <{operandSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, static_len = 64 : i32, static_offset = 0 : i32, static_sizes = array<i64: 64>, static_strides = array<i64: 1>}> : (memref<64xi32>) -> ()
        "aie.end"() : () -> ()
      }) : () -> index
      "aiex.dma_start_task"(%6) : (index) -> ()
      %7 = "aiex.dma_configure_task_for"() <{alloc = @air_In}> ({
        "aie.dma_bd"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, static_len = 32 : i32, static_offset = 0 : i32, static_sizes = array<i64: 32>, static_strides = array<i64: 1>}> : (memref<32xi32>) -> ()
        "aie.end"() : () -> ()
      }) : () -> index
      "aiex.dma_start_task"(%7) : (index) -> ()
      "aiex.dma_await_task"(%6) : (index) -> ()
      "aiex.dma_free_task"(%7) : (index) -> ()
    }) : () -> ()
    "aie.end"() : () -> ()
  }) : () -> ()
}) : () -> ()
