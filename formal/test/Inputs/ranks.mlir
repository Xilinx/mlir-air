"builtin.module"() ({
  "air.channel"() <{channel_type = "gpu_symmetric_heap", size = [], sym_name = "Sig"}> : () -> ()
  "func.func"() <{function_type = (memref<4xi32>) -> (), sym_name = "kernel", sym_visibility = "private"}> ({
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "signalled_read"}> ({
  ^bb0(%arg24: memref<4xi32>, %arg25: memref<4xi32>):
    %23 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.rank"(%23, %arg24, %arg25) <{operandSegmentSizes = array<i32: 0, 0, 1, 2>}> ({
    ^bb0(%arg26: index, %arg27: index, %arg28: memref<4xi32>, %arg29: memref<4xi32>):
      %24 = "arith.constant"() <{value = 0 : index}> : () -> index
      %25 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> {air.symmetric} : () -> memref<4xi32>
      %26 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<1xi32>
      %27 = "arith.cmpi"(%arg26, %24) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%27) ({
        "air.dma_memcpy_nd"(%25, %arg29) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "air.channel.put"(%26) <{chan_name = @Sig, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<1xi32>) -> ()
        "scf.yield"() : () -> ()
      }, {
        "air.channel.get"(%26) <{chan_name = @Sig, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<1xi32>) -> ()
        "air.dma_memcpy_nd"(%arg28, %25) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, src_rank = 0 : i64, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "air.rank_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "unsignalled_read"}> ({
  ^bb0(%arg18: memref<4xi32>, %arg19: memref<4xi32>):
    %19 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.rank"(%19, %arg18, %arg19) <{operandSegmentSizes = array<i32: 0, 0, 1, 2>}> ({
    ^bb0(%arg20: index, %arg21: index, %arg22: memref<4xi32>, %arg23: memref<4xi32>):
      %20 = "arith.constant"() <{value = 0 : index}> : () -> index
      %21 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> {air.symmetric} : () -> memref<4xi32>
      %22 = "arith.cmpi"(%arg20, %20) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%22) ({
        "air.dma_memcpy_nd"(%21, %arg23) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }, {
        "air.dma_memcpy_nd"(%arg22, %21) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, src_rank = 0 : i64, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "air.rank_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>, memref<2xindex>) -> (), sym_name = "translate_read"}> ({
  ^bb0(%arg10: memref<4xi32>, %arg11: memref<4xi32>, %arg12: memref<2xindex>):
    %13 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.rank"(%13, %arg10, %arg11, %arg12) <{operandSegmentSizes = array<i32: 0, 0, 1, 3>}> ({
    ^bb0(%arg13: index, %arg14: index, %arg15: memref<4xi32>, %arg16: memref<4xi32>, %arg17: memref<2xindex>):
      %14 = "arith.constant"() <{value = 0 : index}> : () -> index
      %15 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> {air.symmetric} : () -> memref<4xi32>
      %16 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<1xi32>
      %17 = "arith.cmpi"(%arg13, %14) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%17) ({
        "air.dma_memcpy_nd"(%15, %arg16) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "air.channel.put"(%16) <{chan_name = @Sig, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<1xi32>) -> ()
        "scf.yield"() : () -> ()
      }, {
        %18 = "air.translate"(%15, %arg13, %14, %arg17) : (memref<4xi32>, index, index, memref<2xindex>) -> memref<4xi32>
        "air.channel.get"(%16) <{chan_name = @Sig, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<1xi32>) -> ()
        "air.dma_memcpy_nd"(%arg15, %18) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> ()
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "air.rank_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>, memref<2xindex>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "signalled_read_tokens"}> ({
  ^bb0(%arg4: memref<4xi32>, %arg5: memref<4xi32>):
    %4 = "arith.constant"() <{value = 2 : index}> : () -> index
    "air.rank"(%4, %arg4, %arg5) <{operandSegmentSizes = array<i32: 0, 0, 1, 2>}> ({
    ^bb0(%arg6: index, %arg7: index, %arg8: memref<4xi32>, %arg9: memref<4xi32>):
      %5 = "arith.constant"() <{value = 0 : index}> : () -> index
      %6 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> {air.symmetric} : () -> memref<4xi32>
      %7 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<1xi32>
      %8 = "arith.cmpi"(%arg6, %5) <{predicate = 0 : i64}> : (index, index) -> i1
      "scf.if"(%8) ({
        %11 = "air.dma_memcpy_nd"(%6, %arg9) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> !air.async.token
        %12 = "air.channel.put"(%11, %7) <{chan_name = @Sig, operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (!air.async.token, memref<1xi32>) -> !air.async.token
        "scf.yield"() : () -> ()
      }, {
        %9 = "air.channel.get"(%7) <{chan_name = @Sig, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (memref<1xi32>) -> !air.async.token
        %10 = "air.dma_memcpy_nd"(%9, %arg8, %6) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0, 1, 0, 0, 0>, src_rank = 0 : i64, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (!air.async.token, memref<4xi32>, memref<4xi32>) -> !air.async.token
        "scf.yield"() : () -> ()
      }) : (i1) -> ()
      "air.rank_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "custom_ordered"}> ({
  ^bb0(%arg2: memref<4xi32>, %arg3: memref<4xi32>):
    %2 = "air.custom"(%arg2) <{operandSegmentSizes = array<i32: 0, 1>}> {sym_name = "kernel"} : (memref<4xi32>) -> !air.async.token
    %3 = "air.dma_memcpy_nd"(%2, %arg3, %arg2) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (!air.async.token, memref<4xi32>, memref<4xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "custom_unordered"}> ({
  ^bb0(%arg0: memref<4xi32>, %arg1: memref<4xi32>):
    %0 = "air.custom"(%arg0) <{operandSegmentSizes = array<i32: 0, 1>}> {sym_name = "kernel"} : (memref<4xi32>) -> !air.async.token
    %1 = "air.dma_memcpy_nd"(%arg1, %arg0) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4xi32>, memref<4xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
