"builtin.module"() ({
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "phases"}> ({
  ^bb0(%arg49: memref<8xi32>, %arg50: memref<8xi32>):
    %46 = "arith.constant"() <{value = 1 : index}> : () -> index
    %47 = "arith.constant"() <{value = 2 : index}> : () -> index
    %48 = "arith.constant"() <{value = 4 : index}> : () -> index
    %49:2 = "air.execute"() ({
      %58 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%58) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %50 = "air.herd"(%49#0, %47, %46, %49#1, %arg49) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg57: index, %arg58: index, %arg59: index, %arg60: index, %arg61: memref<4xi32, 2 : i32>, %arg62: memref<8xi32>):
      %55 = "arith.constant"() <{value = 4 : index}> : () -> index
      %56 = "arith.constant"() <{value = 1 : index}> : () -> index
      %57 = "arith.muli"(%arg57, %55) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg61, %arg62, %57, %55, %56) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %51 = "air.herd"(%50, %47, %46, %49#1, %arg50) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg51: index, %arg52: index, %arg53: index, %arg54: index, %arg55: memref<4xi32, 2 : i32>, %arg56: memref<8xi32>):
      %52 = "arith.constant"() <{value = 4 : index}> : () -> index
      %53 = "arith.constant"() <{value = 1 : index}> : () -> index
      %54 = "arith.muli"(%arg51, %52) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg56, %54, %52, %53, %arg55) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "two_names"}> ({
  ^bb0(%arg35: memref<8xi32>, %arg36: memref<8xi32>):
    %34 = "arith.constant"() <{value = 1 : index}> : () -> index
    %35 = "arith.constant"() <{value = 2 : index}> : () -> index
    %36:2 = "air.execute"() ({
      %45 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%45) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %37 = "air.herd"(%36#0, %35, %34, %36#1, %arg35) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "fill"}> ({
    ^bb0(%arg43: index, %arg44: index, %arg45: index, %arg46: index, %arg47: memref<4xi32, 2 : i32>, %arg48: memref<8xi32>):
      %42 = "arith.constant"() <{value = 4 : index}> : () -> index
      %43 = "arith.constant"() <{value = 1 : index}> : () -> index
      %44 = "arith.muli"(%arg43, %42) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg47, %arg48, %44, %42, %43) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %38 = "air.herd"(%37, %35, %34, %36#1, %arg36) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "drain"}> ({
    ^bb0(%arg37: index, %arg38: index, %arg39: index, %arg40: index, %arg41: memref<4xi32, 2 : i32>, %arg42: memref<8xi32>):
      %39 = "arith.constant"() <{value = 4 : index}> : () -> index
      %40 = "arith.constant"() <{value = 1 : index}> : () -> index
      %41 = "arith.muli"(%arg37, %39) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg42, %41, %39, %40, %arg41) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "phases_unordered"}> ({
  ^bb0(%arg21: memref<8xi32>, %arg22: memref<8xi32>):
    %22 = "arith.constant"() <{value = 1 : index}> : () -> index
    %23 = "arith.constant"() <{value = 2 : index}> : () -> index
    %24:2 = "air.execute"() ({
      %33 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%33) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %25 = "air.herd"(%24#0, %23, %22, %24#1, %arg21) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg29: index, %arg30: index, %arg31: index, %arg32: index, %arg33: memref<4xi32, 2 : i32>, %arg34: memref<8xi32>):
      %30 = "arith.constant"() <{value = 4 : index}> : () -> index
      %31 = "arith.constant"() <{value = 1 : index}> : () -> index
      %32 = "arith.muli"(%arg29, %30) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg33, %arg34, %32, %30, %31) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %26 = "air.herd"(%24#0, %23, %22, %24#1, %arg22) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg23: index, %arg24: index, %arg25: index, %arg26: index, %arg27: memref<4xi32, 2 : i32>, %arg28: memref<8xi32>):
      %27 = "arith.constant"() <{value = 4 : index}> : () -> index
      %28 = "arith.constant"() <{value = 1 : index}> : () -> index
      %29 = "arith.muli"(%arg23, %27) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg28, %29, %27, %28, %arg27) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>) -> (), sym_name = "read_first"}> ({
  ^bb0(%arg14: memref<8xi32>):
    %14 = "arith.constant"() <{value = 1 : index}> : () -> index
    %15 = "arith.constant"() <{value = 2 : index}> : () -> index
    %16:2 = "air.execute"() ({
      %21 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2 : i32>
      "air.execute_terminator"(%21) : (memref<4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<4xi32, 2 : i32>)
    %17 = "air.herd"(%16#0, %15, %14, %16#1, %arg14) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg15: index, %arg16: index, %arg17: index, %arg18: index, %arg19: memref<4xi32, 2 : i32>, %arg20: memref<8xi32>):
      %18 = "arith.constant"() <{value = 4 : index}> : () -> index
      %19 = "arith.constant"() <{value = 1 : index}> : () -> index
      %20 = "arith.muli"(%arg15, %18) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg20, %20, %18, %19, %arg19) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2 : i32>) -> ()
      "air.dma_memcpy_nd"(%arg19, %arg20, %20, %18, %19) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32, 2 : i32>, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "phases_partitioned"}> ({
  ^bb0(%arg0: memref<8xi32>, %arg1: memref<8xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    %1 = "arith.constant"() <{value = 2 : index}> : () -> index
    %2:2 = "air.execute"() ({
      %13 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<2x4xi32, 2 : i32>
      "air.execute_terminator"(%13) : (memref<2x4xi32, 2 : i32>) -> ()
    }) : () -> (!air.async.token, memref<2x4xi32, 2 : i32>)
    %3 = "air.herd"(%2#0, %1, %0, %2#1, %arg0) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg8: index, %arg9: index, %arg10: index, %arg11: index, %arg12: memref<2x4xi32, 2 : i32>, %arg13: memref<8xi32>):
      %9 = "arith.constant"() <{value = 0 : index}> : () -> index
      %10 = "arith.constant"() <{value = 4 : index}> : () -> index
      %11 = "arith.constant"() <{value = 1 : index}> : () -> index
      %12 = "arith.muli"(%arg8, %10) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg12, %arg8, %9, %11, %10, %10, %11, %arg13, %12, %10, %11) <{operandSegmentSizes = array<i32: 0, 1, 2, 2, 2, 1, 1, 1, 1>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<2x4xi32, 2 : i32>, index, index, index, index, index, index, memref<8xi32>, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<2x4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    %4 = "air.herd"(%3, %1, %0, %2#1, %arg1) <{operandSegmentSizes = array<i32: 1, 2, 2>, sym_name = "h"}> ({
    ^bb0(%arg2: index, %arg3: index, %arg4: index, %arg5: index, %arg6: memref<2x4xi32, 2 : i32>, %arg7: memref<8xi32>):
      %5 = "arith.constant"() <{value = 0 : index}> : () -> index
      %6 = "arith.constant"() <{value = 4 : index}> : () -> index
      %7 = "arith.constant"() <{value = 1 : index}> : () -> index
      %8 = "arith.muli"(%arg2, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
      "air.dma_memcpy_nd"(%arg7, %8, %6, %7, %arg6, %arg2, %5, %7, %6, %6, %7) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 2, 2, 2>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<8xi32>, index, index, index, memref<2x4xi32, 2 : i32>, index, index, index, index, index, index) -> ()
      "air.herd_terminator"() : () -> ()
    }) : (!air.async.token, index, index, memref<2x4xi32, 2 : i32>, memref<8xi32>) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
