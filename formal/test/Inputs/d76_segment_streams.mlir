// Two segment ops sharing a channel (it is the launch instance's); one segment op with two
// instances (each has its own streams); segment instances that try to communicate.
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "X"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "C"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "two_segments"}> ({
  ^bb0(%arg16: memref<4xi32>, %arg17: memref<4xi32>):
    %11 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%11, %11, %arg16, %arg17) <{operandSegmentSizes = array<i32: 0, 2, 2>}> ({
    ^bb0(%arg18: index, %arg19: index, %arg20: index, %arg21: index, %arg22: memref<4xi32>, %arg23: memref<4xi32>):
      %12 = "air.segment"(%arg22) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "s1"}> ({
      ^bb0(%arg30: memref<4xi32>):
        %17 = "arith.constant"() <{value = 1 : index}> : () -> index
        %18 = "air.herd"(%17, %17, %arg30) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "p"}> ({
        ^bb0(%arg31: index, %arg32: index, %arg33: index, %arg34: index, %arg35: memref<4xi32>):
          %19 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
          "air.dma_memcpy_nd"(%19, %arg35) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32, 2 : i32>, memref<4xi32>) -> ()
          "air.channel.put"(%arg31, %arg32, %19) <{chan_name = @X, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32>) -> !air.async.token
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> !air.async.token
      %13 = "air.segment"(%arg23) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "s2"}> ({
      ^bb0(%arg24: memref<4xi32>):
        %14 = "arith.constant"() <{value = 1 : index}> : () -> index
        %15 = "air.herd"(%14, %14, %arg24) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "c"}> ({
        ^bb0(%arg25: index, %arg26: index, %arg27: index, %arg28: index, %arg29: memref<4xi32>):
          %16 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
          "air.channel.get"(%arg25, %arg26, %16) <{chan_name = @X, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2 : i32>) -> ()
          "air.dma_memcpy_nd"(%arg29, %16) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32, 2 : i32>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32>) -> !air.async.token
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>) -> !air.async.token
      "air.launch_terminator"() : () -> ()
    }) : (index, index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "per_instance"}> ({
  ^bb0(%arg8: memref<8xi32>, %arg9: memref<8xi32>):
    %4 = "arith.constant"() <{value = 1 : index}> : () -> index
    %5 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.segment"(%5, %4, %arg8, %arg9) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "s"}> ({
    ^bb0(%arg10: index, %arg11: index, %arg12: index, %arg13: index, %arg14: memref<8xi32>, %arg15: memref<8xi32>):
      %6 = "arith.constant"() <{value = 1 : index}> : () -> index
      %7 = "arith.constant"() <{value = 4 : index}> : () -> index
      %8 = "arith.muli"(%arg10, %7) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      %9 = "air.channel.put"(%arg14, %8, %7, %6) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<8xi32>, index, index, index) -> !air.async.token
      %10 = "air.channel.get"(%arg15, %8, %7, %6) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>}> : (memref<8xi32>, index, index, index) -> !air.async.token
      "air.segment_terminator"() : () -> ()
    }) : (index, index, memref<8xi32>, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "instances_communicate"}> ({
  ^bb0(%arg0: memref<4xi32>, %arg1: memref<4xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    %1 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.segment"(%1, %0, %arg0, %arg1) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "s"}> ({
    ^bb0(%arg2: index, %arg3: index, %arg4: index, %arg5: index, %arg6: memref<4xi32>, %arg7: memref<4xi32>):
      %2 = "arith.constant"() <{value = 0 : index}> : () -> index
      %3 = "arith.cmpi"(%arg2, %2) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%3) ({
        "air.channel.put"(%arg6) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }, {
        "air.channel.get"(%arg7) <{chan_name = @C, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "air.segment_terminator"() : () -> ()
    }) : (index, index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

