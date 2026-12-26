"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [2, 1], sym_name = "F"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "D"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "E"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "G0"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "G1"}> : () -> ()
  "func.func"() <{function_type = (memref<2x4xi32>) -> (), sym_name = "independent"}> ({
  ^bb0(%arg11: memref<2x4xi32>):
    %12 = "arith.constant"() <{value = 1 : index}> : () -> index
    %13 = "arith.constant"() <{value = 2 : index}> : () -> index
    "scf.forall"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, staticLowerBound = array<i64: 0>, staticStep = array<i64: 1>, staticUpperBound = array<i64: 2>}> ({
    ^bb0(%arg16: index):
      %15 = "arith.constant"() <{value = 0 : index}> : () -> index
      %16 = "arith.constant"() <{value = 4 : index}> : () -> index
      %17 = "arith.constant"() <{value = 1 : index}> : () -> index
      "air.channel.put"(%arg16, %15, %arg11, %arg16, %15, %17, %16, %16, %17) <{chan_name = @F, operandSegmentSizes = array<i32: 0, 2, 1, 2, 2, 2, 0>, static_src_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (index, index, memref<2x4xi32>, index, index, index, index, index, index) -> ()
      "scf.forall.in_parallel"() ({
      ^bb0:
      }) : () -> ()
    }) : () -> ()
    "air.herd"(%13, %12) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
    ^bb0(%arg12: index, %arg13: index, %arg14: index, %arg15: index):
      %14 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.channel.get"(%arg12, %arg13, %14) <{chan_name = @F, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2 : i32>) -> ()
      "memref.dealloc"(%14) : (memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (index, index) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "get_needs_other"}> ({
  ^bb0(%arg8: memref<4xi32>, %arg9: memref<4xi32>):
    "scf.forall"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, staticLowerBound = array<i64: 0>, staticStep = array<i64: 1>, staticUpperBound = array<i64: 2>}> ({
    ^bb0(%arg10: index):
      %10 = "arith.constant"() <{value = 0 : index}> : () -> index
      %11 = "arith.cmpi"(%arg10, %10) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%11) ({
        "air.channel.put"(%arg8) <{chan_name = @D, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }, {
        "air.channel.get"(%arg9) <{chan_name = @D, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "scf.forall.in_parallel"() ({
      ^bb0:
      }) : () -> ()
    }) : () -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "async_ends"}> ({
  ^bb0(%arg5: memref<4xi32>, %arg6: memref<4xi32>):
    "scf.forall"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, staticLowerBound = array<i64: 0>, staticStep = array<i64: 1>, staticUpperBound = array<i64: 2>}> ({
    ^bb0(%arg7: index):
      %6 = "arith.constant"() <{value = 0 : index}> : () -> index
      %7 = "arith.cmpi"(%arg7, %6) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%7) ({
        %9 = "air.channel.put"(%arg5) <{chan_name = @E, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
        "scf.yield"() : () -> ()
      }, {
        %8 = "air.channel.get"(%arg6) <{chan_name = @E, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> !air.async.token
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "scf.forall.in_parallel"() ({
      ^bb0:
      }) : () -> ()
    }) : () -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = () -> (), sym_name = "two_loops"}> ({
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    %1 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.herd"(%1, %0) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
    ^bb0(%arg0: index, %arg1: index, %arg2: index, %arg3: index):
      "scf.forall"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, staticLowerBound = array<i64: 0>, staticStep = array<i64: 1>, staticUpperBound = array<i64: 2>}> ({
      ^bb0(%arg4: index):
        %2 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
        %3 = "arith.constant"() <{value = 0 : index}> : () -> index
        %4 = "arith.cmpi"(%arg0, %3) <{predicate = 0 : i64}> : (index, index) -> i1
        %5 = "arith.cmpi"(%arg4, %3) <{predicate = 0 : i64}> : (index, index) -> i1
        "scf.if"(%4) ({
          "scf.if"(%5) ({
            "air.channel.get"(%2) <{chan_name = @G0, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }, {
            "air.channel.put"(%2) <{chan_name = @G1, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "scf.yield"() : () -> ()
        }, {
          "scf.if"(%5) ({
            "air.channel.get"(%2) <{chan_name = @G1, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }, {
            "air.channel.put"(%2) <{chan_name = @G0, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        "scf.forall.in_parallel"() ({
        ^bb0:
        }) : () -> ()
      }) : () -> ()
      "air.herd_terminator"() : () -> ()
    }) : (index, index) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

