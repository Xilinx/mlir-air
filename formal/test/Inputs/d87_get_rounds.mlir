"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "r"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "r_plain"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32>) -> (), sym_name = "l2_rounds"}> ({
  ^bb0(%arg12: memref<4xi32>):
    %8 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%8, %arg12) <{operandSegmentSizes = array<i32: 0, 1, 1>}> ({
    ^bb0(%arg13: index, %arg14: index, %arg15: memref<4xi32>):
      "air.segment"(%arg15) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg16: memref<4xi32>):
        %9 = "arith.constant"() <{value = 1 : index}> : () -> index
        %10 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 1 : i32>
        "air.herd"(%9, %9) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
        ^bb0(%arg17: index, %arg18: index, %arg19: index, %arg20: index):
          %11 = "arith.constant"() <{value = 0 : index}> : () -> index
          %12 = "arith.constant"() <{value = 1 : index}> : () -> index
          %13 = "arith.constant"() <{value = 3 : index}> : () -> index
          %14 = "arith.constant"() <{value = 7 : i32}> : () -> i32
          %15 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
          "linalg.fill"(%14, %15) <{operandSegmentSizes = array<i32: 1, 1>}> ({
          ^bb0(%arg22: i32, %arg23: i32):
            "linalg.yield"(%arg22) : (i32) -> ()
          }) : (i32, memref<4xi32, 2 : i32>) -> ()
          "scf.for"(%11, %13, %12) ({
          ^bb0(%arg21: index):
            "air.channel.put"(%arg17, %arg18, %15) <{chan_name = @r, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (index, index, index) -> ()
          "memref.dealloc"(%15) : (memref<4xi32, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index) -> ()
        "air.channel.get"(%10) <{chan_name = @r, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> {air.refeed_count = 3 : i32} : (memref<4xi32, 1 : i32>) -> ()
        "air.dma_memcpy_nd"(%arg16, %10) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32, 1 : i32>) -> ()
        "memref.dealloc"(%10) : (memref<4xi32, 1 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>) -> (), sym_name = "l2_no_count"}> ({
  ^bb0(%arg0: memref<4xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%0, %arg0) <{operandSegmentSizes = array<i32: 0, 1, 1>}> ({
    ^bb0(%arg1: index, %arg2: index, %arg3: memref<4xi32>):
      "air.segment"(%arg3) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg4: memref<4xi32>):
        %1 = "arith.constant"() <{value = 1 : index}> : () -> index
        %2 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 1 : i32>
        "air.herd"(%1, %1) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
        ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index):
          %3 = "arith.constant"() <{value = 0 : index}> : () -> index
          %4 = "arith.constant"() <{value = 1 : index}> : () -> index
          %5 = "arith.constant"() <{value = 3 : index}> : () -> index
          %6 = "arith.constant"() <{value = 7 : i32}> : () -> i32
          %7 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
          "linalg.fill"(%6, %7) <{operandSegmentSizes = array<i32: 1, 1>}> ({
          ^bb0(%arg10: i32, %arg11: i32):
            "linalg.yield"(%arg10) : (i32) -> ()
          }) : (i32, memref<4xi32, 2 : i32>) -> ()
          "scf.for"(%3, %5, %4) ({
          ^bb0(%arg9: index):
            "air.channel.put"(%arg5, %arg6, %7) <{chan_name = @r_plain, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (index, index, index) -> ()
          "memref.dealloc"(%7) : (memref<4xi32, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index) -> ()
        "air.channel.get"(%2) <{chan_name = @r_plain, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32, 1 : i32>) -> ()
        "air.dma_memcpy_nd"(%arg4, %2) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32, 1 : i32>) -> ()
        "memref.dealloc"(%2) : (memref<4xi32, 1 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
