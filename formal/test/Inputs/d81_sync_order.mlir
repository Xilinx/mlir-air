"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "C"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "L"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "put_then_get"}> ({
  ^bb0(%arg35: memref<4xi32>, %arg36: memref<4xi32>):
    "air.channel.put"(%arg35) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
    "air.channel.get"(%arg36) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "get_then_put"}> ({
  ^bb0(%arg33: memref<4xi32>, %arg34: memref<4xi32>):
    "air.channel.get"(%arg34) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
    "air.channel.put"(%arg33) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (), sym_name = "fifo_order"}> ({
  ^bb0(%arg29: memref<4xi32>, %arg30: memref<4xi32>, %arg31: memref<4xi32>, %arg32: memref<4xi32>):
    "air.channel.put"(%arg29) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
    "air.channel.put"(%arg30) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
    "air.channel.get"(%arg31) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
    "air.channel.get"(%arg32) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "ends_ordered_through_copy"}> ({
  ^bb0(%arg27: memref<4xi32>, %arg28: memref<4xi32>):
    "air.channel.put"(%arg27) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
    "memref.copy"(%arg28, %arg27) : (memref<4xi32>, memref<4xi32>) -> ()
    "air.channel.get"(%arg27) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (), sym_name = "launch_to_herd"}> ({
  ^bb0(%arg11: memref<4xi32>, %arg12: memref<4xi32>, %arg13: memref<4xi32>):
    %3 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%3, %3, %arg11, %arg12, %arg13) <{operandSegmentSizes = array<i32: 0, 2, 3>}> ({
    ^bb0(%arg14: index, %arg15: index, %arg16: index, %arg17: index, %arg18: memref<4xi32>, %arg19: memref<4xi32>, %arg20: memref<4xi32>):
      "air.channel.put"(%arg18) <{chan_name = @L, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
      "air.segment"(%arg19) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg21: memref<4xi32>):
        %4 = "arith.constant"() <{value = 1 : index}> : () -> index
        "air.herd"(%4, %4, %arg21) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "h"}> ({
        ^bb0(%arg22: index, %arg23: index, %arg24: index, %arg25: index, %arg26: memref<4xi32>):
          "air.channel.get"(%arg22, %arg23, %arg26) <{chan_name = @L, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> ()
      "memref.copy"(%arg19, %arg20) : (memref<4xi32>, memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, index, memref<4xi32>, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "tiles_race"}> ({
  ^bb0(%arg3: memref<4xi32>, %arg4: memref<4xi32>):
    %1 = "arith.constant"() <{value = 2 : index}> : () -> index
    %2 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.herd"(%1, %2, %arg3, %arg4) <{operandSegmentSizes = array<i32: 0, 2, 2>}> ({
    ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: memref<4xi32>, %arg10: memref<4xi32>):
      "memref.copy"(%arg9, %arg10) : (memref<4xi32>, memref<4xi32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (index, index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (), sym_name = "async_then_sync"}> ({
  ^bb0(%arg0: memref<4xi32>, %arg1: memref<4xi32>, %arg2: memref<4xi32>):
    %0 = "air.dma_memcpy_nd"(%arg1, %arg0) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> !air.async.token
    "memref.copy"(%arg2, %arg0) : (memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
