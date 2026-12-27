"builtin.module"() ({
  "func.func"() <{function_type = () -> (), sym_name = "pattern_on_view"}> ({
    %19 = "arith.constant"() <{value = 1 : index}> : () -> index
    %20 = "arith.constant"() <{value = 3 : index}> : () -> index
    %21 = "arith.constant"() <{value = 7 : index}> : () -> index
    %22 = "arith.constant"() <{value = 5 : i16}> : () -> i16
    %23 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi16>
    %24 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi16>
    %25:2 = "air.execute"() ({
      %31 = "memref.subview"(%23) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 1, 0>, static_sizes = array<i64: 1, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi16>) -> memref<8xi16, strided<[1], offset: 8>>
      "air.execute_terminator"(%31) : (memref<8xi16, strided<[1], offset: 8>>) -> ()
    }) : () -> (!air.async.token, memref<8xi16, strided<[1], offset: 8>>)
    %26 = "arith.constant"() <{value = 2 : index}> : () -> index
    %27 = "arith.constant"() <{value = 4 : index}> : () -> index
    %28 = "air.dma_memcpy_nd"(%25#0, %24, %25#1, %26, %27, %19) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0, 1, 1, 1, 1>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (!air.async.token, memref<4xi16>, memref<8xi16, strided<[1], offset: 8>>, index, index, index) -> !air.async.token
    %29 = "air.execute"() ({
      "memref.store"(%22, %23, %19, %20) : (i16, memref<4x8xi16>, index, index) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    %30 = "air.execute"() ({
      "memref.store"(%22, %23, %19, %21) : (i16, memref<4x8xi16>, index, index) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    "air.wait_all"(%28, %29, %30) : (!air.async.token, !air.async.token, !air.async.token) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = () -> (), sym_name = "fills_disjoint"}> ({
    %13 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %14 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi32>
    %15 = "air.execute"() ({
      %18 = "memref.subview"(%14) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1]>>
      "linalg.fill"(%13, %18) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg10: i32, %arg11: i32):
        "linalg.yield"(%arg10) : (i32) -> ()
      }) : (i32, memref<2x8xi32, strided<[8, 1]>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    %16 = "air.execute"() ({
      %17 = "memref.subview"(%14) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 2, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1], offset: 16>>
      "linalg.fill"(%13, %17) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg8: i32, %arg9: i32):
        "linalg.yield"(%arg8) : (i32) -> ()
      }) : (i32, memref<2x8xi32, strided<[8, 1], offset: 16>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    "air.wait_all"(%15, %16) : (!air.async.token, !air.async.token) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = () -> (), sym_name = "fills_overlap"}> ({
    %7 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %8 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi32>
    %9 = "air.execute"() ({
      %12 = "memref.subview"(%8) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1]>>
      "linalg.fill"(%7, %12) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg6: i32, %arg7: i32):
        "linalg.yield"(%arg6) : (i32) -> ()
      }) : (i32, memref<2x8xi32, strided<[8, 1]>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    %10 = "air.execute"() ({
      %11 = "memref.subview"(%8) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 1, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1], offset: 8>>
      "linalg.fill"(%7, %11) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg4: i32, %arg5: i32):
        "linalg.yield"(%arg4) : (i32) -> ()
      }) : (i32, memref<2x8xi32, strided<[8, 1], offset: 8>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    "air.wait_all"(%9, %10) : (!air.async.token, !air.async.token) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (i1) -> (), sym_name = "nested_output_read"}> ({
  ^bb0(%arg0: i1):
    %0 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %1 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4x8xi32>
    %2 = "air.execute"() ({
      %5 = "memref.subview"(%1) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1]>>
      "linalg.generic"(%5) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
      ^bb0(%arg3: i32):
        %6 = "scf.if"(%arg0) ({
          "scf.yield"(%arg3) : (i32) -> ()
        }, {
          "scf.yield"(%0) : (i32) -> ()
        }) : (i1) -> i32
        "linalg.yield"(%6) : (i32) -> ()
      }) : (memref<2x8xi32, strided<[8, 1]>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    %3 = "air.execute"() ({
      %4 = "memref.subview"(%1) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 1, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>}> : (memref<4x8xi32>) -> memref<2x8xi32, strided<[8, 1], offset: 8>>
      "linalg.fill"(%0, %4) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      ^bb0(%arg1: i32, %arg2: i32):
        "linalg.yield"(%arg1) : (i32) -> ()
      }) : (i32, memref<2x8xi32, strided<[8, 1], offset: 8>>) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    "air.wait_all"(%2, %3) : (!air.async.token, !air.async.token) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
