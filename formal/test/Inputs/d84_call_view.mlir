// Each core of a 2x1 herd passes its row of a buffer allocated outside the herd to an external
// call, then sends that row: the calls touch only their rows (D84), so the cores do not race.
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [2], sym_name = "Out"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32, strided<[1], offset: ?>, 2 : i32>) -> (), sym_name = "fill", sym_visibility = "private"}> ({
  }) : () -> ()
  "func.func"() <{function_type = (memref<2x4xi32>) -> (), sym_name = "f"}> ({
  ^bb0(%arg0: memref<2x4xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%0, %0, %arg0) <{operandSegmentSizes = array<i32: 0, 2, 1>}> ({
    ^bb0(%arg1: index, %arg2: index, %arg3: index, %arg4: index, %arg5: memref<2x4xi32>):
      "air.segment"(%arg5) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg6: memref<2x4xi32>):
        %1 = "arith.constant"() <{value = 2 : index}> : () -> index
        %2 = "arith.constant"() <{value = 1 : index}> : () -> index
        %3 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<2x4xi32, 2 : i32>
        "air.herd"(%1, %2, %3) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "h"}> ({
        ^bb0(%arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: memref<2x4xi32, 2 : i32>):
          %6 = "memref.subview"(%arg11, %arg7) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: -9223372036854775808, 0>, static_sizes = array<i64: 1, 4>, static_strides = array<i64: 1, 1>}> : (memref<2x4xi32, 2 : i32>, index) -> memref<4xi32, strided<[1], offset: ?>, 2 : i32>
          "func.call"(%6) <{callee = @fill}> : (memref<4xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
          "air.channel.put"(%arg7, %6) <{chan_name = @Out, operandSegmentSizes = array<i32: 0, 1, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, memref<4xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<2x4xi32, 2 : i32>) -> ()
        %4 = "arith.constant"() <{value = 0 : index}> : () -> index
        %5 = "arith.constant"() <{value = 1 : index}> : () -> index
        "air.channel.get"(%4, %arg6, %4, %4) <{chan_name = @Out, operandSegmentSizes = array<i32: 0, 1, 1, 2, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: 1, 4>, static_dst_strides = array<i64: 4, 1>}> : (index, memref<2x4xi32>, index, index) -> ()
        "air.channel.get"(%5, %arg6, %5, %4) <{chan_name = @Out, operandSegmentSizes = array<i32: 0, 1, 1, 2, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: 1, 4>, static_dst_strides = array<i64: 4, 1>}> : (index, memref<2x4xi32>, index, index) -> ()
        "memref.dealloc"(%3) : (memref<2x4xi32, 2 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<2x4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, index, memref<2x4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
