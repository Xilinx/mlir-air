"builtin.module"() ({
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "phases"}> ({
  ^bb0(%arg35: memref<8xi32>, %arg36: memref<8xi32>):
    %32 = "arith.constant"() <{value = 1 : index}> : () -> index
    %33 = "arith.constant"() <{value = 2 : index}> : () -> index
    %34 = "arith.constant"() <{value = 4 : index}> : () -> index
    %35:2 = "air.execute"() ({
      %44 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%44) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %36 = "air.herd"(%35#0, %33, %32, %35#1, %arg35) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg43: index, %arg44: index, %arg45: index, %arg46: index, %arg47: memref<4xi32, 2 : i32>, %arg48: memref<8xi32>):
      %41 = "arith.constant"() <{value = 4 : index}> : () -> index
      %42 = "arith.constant"() <{value = 1 : index}> : () -> index
      %43 = "arith.muli"(%arg43, %41) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg47, %arg48, %43, %41, %42) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %37 = "air.herd"(%36, %33, %32, %35#1, %arg36) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg37: index, %arg38: index, %arg39: index, %arg40: index, %arg41: memref<4xi32, 2 : i32>, %arg42: memref<8xi32>):
      %38 = "arith.constant"() <{value = 4 : index}> : () -> index
      %39 = "arith.constant"() <{value = 1 : index}> : () -> index
      %40 = "arith.muli"(%arg37, %38) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg42, %40, %38, %39, %arg41) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "two_names"}> ({
  ^bb0(%arg21: memref<8xi32>, %arg22: memref<8xi32>):
    %20 = "arith.constant"() <{value = 1 : index}> : () -> index
    %21 = "arith.constant"() <{value = 2 : index}> : () -> index
    %22:2 = "air.execute"() ({
      %31 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%31) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %23 = "air.herd"(%22#0, %21, %20, %22#1, %arg21) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "fill"}> ({
    ^bb0(%arg29: index, %arg30: index, %arg31: index, %arg32: index, %arg33: memref<4xi32, 2 : i32>, %arg34: memref<8xi32>):
      %28 = "arith.constant"() <{value = 4 : index}> : () -> index
      %29 = "arith.constant"() <{value = 1 : index}> : () -> index
      %30 = "arith.muli"(%arg29, %28) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg33, %arg34, %30, %28, %29) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %24 = "air.herd"(%23, %21, %20, %22#1, %arg22) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "drain"}> ({
    ^bb0(%arg23: index, %arg24: index, %arg25: index, %arg26: index, %arg27: memref<4xi32, 2 : i32>, %arg28: memref<8xi32>):
      %25 = "arith.constant"() <{value = 4 : index}> : () -> index
      %26 = "arith.constant"() <{value = 1 : index}> : () -> index
      %27 = "arith.muli"(%arg23, %25) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg28, %27, %25, %26, %arg27) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "phases_unordered"}> ({
  ^bb0(%arg7: memref<8xi32>, %arg8: memref<8xi32>):
    %8 = "arith.constant"() <{value = 1 : index}> : () -> index
    %9 = "arith.constant"() <{value = 2 : index}> : () -> index
    %10:2 = "air.execute"() ({
      %19 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%19) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %11 = "air.herd"(%10#0, %9, %8, %10#1, %arg7) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg15: index, %arg16: index, %arg17: index, %arg18: index, %arg19: memref<4xi32, 2 : i32>, %arg20: memref<8xi32>):
      %16 = "arith.constant"() <{value = 4 : index}> : () -> index
      %17 = "arith.constant"() <{value = 1 : index}> : () -> index
      %18 = "arith.muli"(%arg15, %16) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg19, %arg20, %18, %16, %17) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %12 = "air.herd"(%10#0, %9, %8, %10#1, %arg8) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg9: index, %arg10: index, %arg11: index, %arg12: index, %arg13: memref<4xi32, 2 : i32>, %arg14: memref<8xi32>):
      %13 = "arith.constant"() <{value = 4 : index}> : () -> index
      %14 = "arith.constant"() <{value = 1 : index}> : () -> index
      %15 = "arith.muli"(%arg9, %13) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg14, %15, %13, %14, %arg13) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>) -> (), sym_name = "read_first"}> ({
  ^bb0(%arg0: memref<8xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    %1 = "arith.constant"() <{value = 2 : index}> : () -> index
    %2:2 = "air.execute"() ({
      %7 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%7) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %3 = "air.herd"(%2#0, %1, %0, %2#1, %arg0) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg1: index, %arg2: index, %arg3: index, %arg4: index, %arg5: memref<4xi32, 2 : i32>, %arg6: memref<8xi32>):
      %4 = "arith.constant"() <{value = 4 : index}> : () -> index
      %5 = "arith.constant"() <{value = 1 : index}> : () -> index
      %6 = "arith.muli"(%arg1, %4) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg6, %6, %4, %5, %arg5) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.dma_memcpy_nd"(%arg5, %arg6, %6, %4, %5) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
