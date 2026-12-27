"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [2, 1], sym_name = "A"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [2, 1], sym_name = "B"}> : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "per_core_tile"}> ({
  ^bb0(%arg70: memref<8xi32>, %arg71: memref<8xi32>):
    %44 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%44, %arg70, %arg71) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg72: index, %arg73: index, %arg74: memref<8xi32>, %arg75: memref<8xi32>):
      "air.segment"(%arg74, %arg75) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%arg76: memref<8xi32>, %arg77: memref<8xi32>):
        %45 = "arith.constant"() <{value = 0 : index}> : () -> index
        %46 = "arith.constant"() <{value = 1 : index}> : () -> index
        %47 = "arith.constant"() <{value = 2 : index}> : () -> index
        %48 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%45, %45, %arg76, %45, %48, %46) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%46, %45, %arg76, %48, %48, %46) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %49 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%47, %46, %49, %arg77) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "h"}> ({
        ^bb0(%arg78: index, %arg79: index, %arg80: index, %arg81: index, %arg82: memref<4xi32, 2>, %arg83: memref<8xi32>):
          %50 = "arith.constant"() <{value = 1 : index}> : () -> index
          %51 = "arith.constant"() <{value = 4 : index}> : () -> index
          "air.channel.get"(%arg78, %arg79, %arg82) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          %52 = "arith.muli"(%arg78, %51) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
          "air.dma_memcpy_nd"(%arg83, %52, %51, %50, %arg82) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>, memref<8xi32>) -> ()
        "memref.dealloc"(%49) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>, memref<8xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "read_before_write"}> ({
  ^bb0(%arg56: memref<8xi32>, %arg57: memref<8xi32>):
    %35 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%35, %arg56, %arg57) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg58: index, %arg59: index, %arg60: memref<8xi32>, %arg61: memref<8xi32>):
      "air.segment"(%arg60, %arg61) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%arg62: memref<8xi32>, %arg63: memref<8xi32>):
        %36 = "arith.constant"() <{value = 0 : index}> : () -> index
        %37 = "arith.constant"() <{value = 1 : index}> : () -> index
        %38 = "arith.constant"() <{value = 2 : index}> : () -> index
        %39 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%36, %36, %arg62, %36, %39, %37) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%37, %36, %arg62, %39, %39, %37) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %40 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%38, %37, %40, %arg63) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "h"}> ({
        ^bb0(%arg64: index, %arg65: index, %arg66: index, %arg67: index, %arg68: memref<4xi32, 2>, %arg69: memref<8xi32>):
          %41 = "arith.constant"() <{value = 1 : index}> : () -> index
          %42 = "arith.constant"() <{value = 4 : index}> : () -> index
          %43 = "arith.muli"(%arg64, %42) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
          "air.dma_memcpy_nd"(%arg69, %43, %42, %41, %arg68) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2>) -> ()
          "air.channel.get"(%arg64, %arg65, %arg68) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>, memref<8xi32>) -> ()
        "memref.dealloc"(%40) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>, memref<8xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<4xi32>) -> (), sym_name = "herd_to_herd"}> ({
  ^bb0(%arg37: memref<8xi32>, %arg38: memref<4xi32>):
    %23 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%23, %arg37, %arg38) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg39: index, %arg40: index, %arg41: memref<8xi32>, %arg42: memref<4xi32>):
      "air.segment"(%arg41, %arg42) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%arg43: memref<8xi32>, %arg44: memref<4xi32>):
        %24 = "arith.constant"() <{value = 0 : index}> : () -> index
        %25 = "arith.constant"() <{value = 1 : index}> : () -> index
        %26 = "arith.constant"() <{value = 2 : index}> : () -> index
        %27 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%24, %24, %arg43, %24, %26, %25) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%25, %24, %arg43, %27, %26, %25) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %28 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%26, %25, %28) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "w"}> ({
        ^bb0(%arg51: index, %arg52: index, %arg53: index, %arg54: index, %arg55: memref<4xi32, 2>):
          %32 = "arith.constant"() <{value = 1 : index}> : () -> index
          %33 = "arith.constant"() <{value = 2 : index}> : () -> index
          %34 = "arith.muli"(%arg51, %33) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
          "air.channel.get"(%arg51, %arg52, %arg55, %34, %33, %32) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>}> : (index, index, memref<4xi32, 2>, index, index, index) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>) -> ()
        "air.herd"(%26, %25, %28, %arg44) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "r"}> ({
        ^bb0(%arg45: index, %arg46: index, %arg47: index, %arg48: index, %arg49: memref<4xi32, 2>, %arg50: memref<4xi32>):
          %29 = "arith.constant"() <{value = 1 : index}> : () -> index
          %30 = "arith.constant"() <{value = 2 : index}> : () -> index
          %31 = "arith.muli"(%arg45, %30) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
          "air.dma_memcpy_nd"(%arg50, %31, %30, %29, %arg49, %31, %30, %29) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 1, 1>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (memref<4xi32>, index, index, index, memref<4xi32, 2>, index, index, index) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>, memref<4xi32>) -> ()
        "memref.dealloc"(%28) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>, memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "cores_synchronise"}> ({
  ^bb0(%arg23: memref<8xi32>, %arg24: memref<8xi32>):
    %12 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%12, %arg23, %arg24) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg25: index, %arg26: index, %arg27: memref<8xi32>, %arg28: memref<8xi32>):
      "air.segment"(%arg27, %arg28) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%arg29: memref<8xi32>, %arg30: memref<8xi32>):
        %13 = "arith.constant"() <{value = 0 : index}> : () -> index
        %14 = "arith.constant"() <{value = 1 : index}> : () -> index
        %15 = "arith.constant"() <{value = 2 : index}> : () -> index
        %16 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%13, %13, %arg29, %13, %16, %14) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%14, %13, %arg29, %16, %16, %14) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %17 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%15, %14, %17, %arg30) <{operandSegmentSizes = array<i32: 0, 2, 2>, sym_name = "h"}> ({
        ^bb0(%arg31: index, %arg32: index, %arg33: index, %arg34: index, %arg35: memref<4xi32, 2>, %arg36: memref<8xi32>):
          %18 = "arith.constant"() <{value = 1 : index}> : () -> index
          %19 = "arith.constant"() <{value = 4 : index}> : () -> index
          %20 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
          "air.channel.get"(%arg31, %arg32, %arg35) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          %21 = "air.channel.put"(%arg31, %arg32, %arg35) <{chan_name = @B, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> !air.async.token
          "air.channel.get"(%arg31, %arg32, %20) <{chan_name = @B, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          "air.wait_all"(%21) : (!air.async.token) -> ()
          %22 = "arith.muli"(%arg31, %19) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
          "air.dma_memcpy_nd"(%arg36, %22, %19, %18, %20) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2>) -> ()
          "memref.dealloc"(%20) : (memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>, memref<8xi32>) -> ()
        "memref.dealloc"(%17) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>, memref<8xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>, memref<8xi32>) -> (), sym_name = "read_after_herd"}> ({
  ^bb0(%arg10: memref<8xi32>, %arg11: memref<8xi32>):
    %6 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%6, %arg10, %arg11) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%arg12: index, %arg13: index, %arg14: memref<8xi32>, %arg15: memref<8xi32>):
      "air.segment"(%arg14, %arg15) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%arg16: memref<8xi32>, %arg17: memref<8xi32>):
        %7 = "arith.constant"() <{value = 0 : index}> : () -> index
        %8 = "arith.constant"() <{value = 1 : index}> : () -> index
        %9 = "arith.constant"() <{value = 2 : index}> : () -> index
        %10 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%7, %7, %arg16, %7, %10, %8) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%8, %7, %arg16, %10, %10, %8) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %11 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%9, %8, %11) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "h"}> ({
        ^bb0(%arg18: index, %arg19: index, %arg20: index, %arg21: index, %arg22: memref<4xi32, 2>):
          "air.channel.get"(%arg18, %arg19, %arg22) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>) -> ()
        "air.dma_memcpy_nd"(%arg17, %7, %10, %8, %11) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<8xi32>, index, index, index, memref<4xi32, 2>) -> ()
        "memref.dealloc"(%11) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>, memref<8xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<8xi32>) -> (), sym_name = "write_only"}> ({
  ^bb0(%arg0: memref<8xi32>):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%0, %arg0) <{operandSegmentSizes = array<i32: 0, 1, 1>}> ({
    ^bb0(%arg1: index, %arg2: index, %arg3: memref<8xi32>):
      "air.segment"(%arg3) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg4: memref<8xi32>):
        %1 = "arith.constant"() <{value = 0 : index}> : () -> index
        %2 = "arith.constant"() <{value = 1 : index}> : () -> index
        %3 = "arith.constant"() <{value = 2 : index}> : () -> index
        %4 = "arith.constant"() <{value = 4 : index}> : () -> index
        "air.channel.put"(%1, %1, %arg4, %1, %4, %2) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        "air.channel.put"(%2, %1, %arg4, %4, %4, %2) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 1, 1, 1, 0>, static_src_offsets = array<i64: -9223372036854775808>, static_src_sizes = array<i64: -9223372036854775808>, static_src_strides = array<i64: -9223372036854775808>}> : (index, index, memref<8xi32>, index, index, index) -> ()
        %5 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
        "air.herd"(%3, %2, %5) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "h"}> ({
        ^bb0(%arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: memref<4xi32, 2>):
          "air.channel.get"(%arg5, %arg6, %arg9) <{chan_name = @A, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<4xi32, 2>) -> ()
        "memref.dealloc"(%5) : (memref<4xi32, 2>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<8xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<8xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
