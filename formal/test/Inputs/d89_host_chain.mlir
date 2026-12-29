// A host chain (D89). The launch sends %arg0 (4x8) to an L2 buffer. Before a loop of %arg3 trips,
// one air.channel.issue gives the length %arg2 (rows) to every run of the put in that loop; the
// herd gets %arg2 rows %arg3 times and copies them to the first %arg2 rows of %arg1.
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "cin"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "c"}> : () -> ()
  "func.func"() <{function_type = (memref<4x8xi32>, memref<4x8xi32>, i32, i32) -> (), sym_name = "chain"}> ({
  ^bb0(%arg0: memref<4x8xi32>, %arg1: memref<4x8xi32>, %arg2: i32, %arg3: i32):
    "air.launch"(%arg0, %arg1, %arg2, %arg3) <{operandSegmentSizes = array<i32: 0, 0, 4>}> ({
    ^bb0(%arg4: memref<4x8xi32>, %arg5: memref<4x8xi32>, %arg6: i32, %arg7: i32):
      "air.channel.put"(%arg4) <{chan_name = @cin, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4x8xi32>) -> ()
      "air.segment"(%arg5, %arg6, %arg7) <{operandSegmentSizes = array<i32: 0, 0, 3>, sym_name = "seg"}> ({
      ^bb0(%arg8: memref<4x8xi32>, %arg9: i32, %arg10: i32):
        %0 = "arith.constant"() <{value = 0 : index}> : () -> index
        %1 = "arith.constant"() <{value = 1 : index}> : () -> index
        %2 = "arith.index_cast"(%arg9) : (i32) -> index
        %3 = "arith.index_cast"(%arg10) : (i32) -> index
        %4 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi32, 1 : i32>
        "air.channel.get"(%4) <{chan_name = @cin, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4x8xi32, 1 : i32>) -> ()
        "air.channel.issue"(%2, %3) <{chan_name = @c, issue_id = 0 : i64, operandSegmentSizes = array<i32: 0, 0, 0, 1, 1>}> {air.host_chain} : (index, index) -> ()
        "scf.for"(%0, %3, %1) ({
        ^bb0(%arg19: index):
          "air.channel.put"(%4) <{chan_name = @c, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> {air.host_chain = 0 : i64} : (memref<4x8xi32, 1 : i32>) -> ()
          "scf.yield"() : () -> ()
        }) : (index, index, index) -> ()
        "air.herd"(%1, %1, %arg8, %2, %3) <{operandSegmentSizes = array<i32: 0, 2, 3>, sym_name = "h"}> ({
        ^bb0(%arg11: index, %arg12: index, %arg13: index, %arg14: index, %arg15: memref<4x8xi32>, %arg16: index, %arg17: index):
          %5 = "arith.constant"() <{value = 0 : index}> : () -> index
          %6 = "arith.constant"() <{value = 1 : index}> : () -> index
          %7 = "arith.constant"() <{value = 8 : index}> : () -> index
          "scf.for"(%5, %arg17, %6) ({
          ^bb0(%arg18: index):
            %8 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi32, 2 : i32>
            "air.channel.get"(%8, %5, %5, %arg16, %7, %7, %6) <{chan_name = @c, operandSegmentSizes = array<i32: 0, 0, 1, 2, 2, 2>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<4x8xi32, 2 : i32>, index, index, index, index, index, index) -> ()
            "air.dma_memcpy_nd"(%arg15, %5, %5, %arg16, %7, %7, %6, %8, %5, %5, %arg16, %7, %7, %6) <{operandSegmentSizes = array<i32: 0, 1, 2, 2, 2, 1, 2, 2, 2>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>, static_src_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<4x8xi32>, index, index, index, index, index, index, memref<4x8xi32, 2 : i32>, index, index, index, index, index, index) -> ()
            "memref.dealloc"(%8) : (memref<4x8xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (index, index, index) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4x8xi32>, index, index) -> ()
        "memref.dealloc"(%4) : (memref<4x8xi32, 1 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4x8xi32>, i32, i32) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (memref<4x8xi32>, memref<4x8xi32>, i32, i32) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

