"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "g"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "l1_count"}> ({
  ^bb0(%arg0: memref<4xi32>, %arg1: memref<4xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%0, %arg0, %arg1) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg2: index, %arg3: index, %arg4: memref<4xi32>, %arg5: memref<4xi32>):
      %1 = "arith.constant"() <{value = 0 : index}> : () -> index
      "air.channel.put"(%1, %1, %arg4) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32>) -> ()
      "air.segment"(%arg5) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg6: memref<4xi32>):
        %2 = "arith.constant"() <{value = 1 : index}> : () -> index
        "air.herd"(%2, %2, %arg6) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "h"}> ({
        ^bb0(%arg7: index, %arg8: index, %arg9: index, %arg10: index, %arg11: memref<4xi32>):
          %3 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
          "air.channel.get"(%arg7, %arg8, %3) <{chan_name = @g, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> {air.refeed_count = 5 : i32} : (index, index, memref<4xi32, 2 : i32>) -> ()
          "air.dma_memcpy_nd"(%arg11, %3) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32, 2 : i32>) -> ()
          "memref.dealloc"(%3) : (memref<4xi32, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
