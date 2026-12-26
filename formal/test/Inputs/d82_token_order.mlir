"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "g"}> {broadcast_shape = [1, 2]} : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "C"}> : () -> ()
  "func.func"() <{function_type = (memref<64xi32, 1 : i32>) -> (), sym_name = "dealloc_after_herd"}> ({
  ^bb0(%arg12: memref<64xi32, 1 : i32>):
    %18 = "arith.constant"() <{value = 1 : index}> : () -> index
    %19 = "arith.constant"() <{value = 2 : index}> : () -> index
    %20 = "air.channel.put"(%arg12) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<64xi32, 1 : i32>) -> !air.async.token
    %21 = "air.herd"(%18, %19) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
    ^bb0(%arg13: index, %arg14: index, %arg15: index, %arg16: index):
      %23 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<64xi32, 2 : i32>
      %24 = "air.channel.get"(%arg13, %arg14, %23) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<64xi32, 2 : i32>) -> !air.async.token
      "air.herd_terminator"() : () -> ()
    }) : (index, index) -> !air.async.token
    %22 = "air.execute"(%21) ({
      "memref.dealloc"(%arg12) : (memref<64xi32, 1 : i32>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : (!air.async.token) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<64xi32, 1 : i32>) -> (), sym_name = "dealloc_after_herd_and_put"}> ({
  ^bb0(%arg7: memref<64xi32, 1 : i32>):
    %11 = "arith.constant"() <{value = 1 : index}> : () -> index
    %12 = "arith.constant"() <{value = 2 : index}> : () -> index
    %13 = "air.channel.put"(%arg7) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<64xi32, 1 : i32>) -> !air.async.token
    %14 = "air.herd"(%11, %12) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
    ^bb0(%arg8: index, %arg9: index, %arg10: index, %arg11: index):
      %16 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<64xi32, 2 : i32>
      %17 = "air.channel.get"(%arg8, %arg9, %16) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<64xi32, 2 : i32>) -> !air.async.token
      "air.herd_terminator"() : () -> ()
    }) : (index, index) -> !air.async.token
    %15 = "air.execute"(%14, %13) ({
      "memref.dealloc"(%arg7) : (memref<64xi32, 1 : i32>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : (!air.async.token, !air.async.token) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>) -> (), sym_name = "shift_down"}> ({
  ^bb0(%arg6: memref<4xi32>):
    %6 = "arith.constant"() <{value = 0 : index}> : () -> index
    %7 = "arith.constant"() <{value = 1 : index}> : () -> index
    %8 = "arith.constant"() <{value = 2 : index}> : () -> index
    %9 = "air.channel.put"(%arg6, %7, %8, %7) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32>, index, index, index) -> !air.async.token
    %10 = "air.channel.get"(%arg6, %6, %8, %7) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>}> : (memref<4xi32>, index, index, index) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (), sym_name = "overwrite_after_get"}> ({
  ^bb0(%arg3: memref<4xi32>, %arg4: memref<4xi32>, %arg5: memref<4xi32>):
    %3 = "air.channel.put"(%arg3) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
    %4 = "air.channel.get"(%arg4) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
    %5 = "air.execute"(%4) ({
      "memref.copy"(%arg5, %arg3) : (memref<4xi32>, memref<4xi32>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : (!air.async.token) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (), sym_name = "overwrite_after_put"}> ({
  ^bb0(%arg0: memref<4xi32>, %arg1: memref<4xi32>, %arg2: memref<4xi32>):
    %0 = "air.channel.put"(%arg0) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
    %1 = "air.channel.get"(%arg1) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
    %2 = "air.execute"(%1, %0) ({
      "memref.copy"(%arg2, %arg0) : (memref<4xi32>, memref<4xi32>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : (!air.async.token, !air.async.token) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

