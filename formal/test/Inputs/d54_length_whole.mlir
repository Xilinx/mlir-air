// From test/xrt/60_host_issued_l2_length, after aircc's passes up to air-to-aie: the memtile
// sends the first %arg2 rows of its whole 8x256 buffer; the host's air.channel.issue gives that
// length (D54.3).
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "KvIn"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "KvOut"}> : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "YOut"}> : () -> ()
  "func.func"() <{function_type = (memref<8x256xi32>, memref<8x256xi32>, i32) -> (), sym_name = "host_issue_l2"}> ({
  ^bb0(%arg0: memref<8x256xi32>, %arg1: memref<8x256xi32>, %arg2: i32):
    %0 = "arith.constant"() <{value = 1 : index}> : () -> index
    %1 = "air.launch"(%0, %0, %arg0, %arg1, %arg2) <{operandSegmentSizes = array<i32: 0, 2, 3>}> ({
    ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: memref<8x256xi32>, %arg8: memref<8x256xi32>, %arg9: i32):
      %2 = "air.channel.put"(%arg7) <{chan_name = @KvIn, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> {id = 1 : i32} : (memref<8x256xi32>) -> !air.async.token
      %3 = "air.segment"(%arg9) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "seg"}> ({
      ^bb0(%arg10: i32):
        %6 = "arith.constant"() <{value = 1 : index}> : () -> index
        %7:2 = "air.execute"() ({
          %33 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<8x256xi32, 1 : i32>
          "air.execute_terminator"(%33) : (memref<8x256xi32, 1 : i32>) -> ()
        }) : () -> (!air.async.token, memref<8x256xi32, 1 : i32>)
        %8 = "air.channel.get"(%7#0, %7#1) <{chan_name = @KvIn, operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> {id = 2 : i32} : (!air.async.token, memref<8x256xi32, 1 : i32>) -> !air.async.token
        %9 = "arith.index_cast"(%arg10) : (i32) -> index
        "air.channel.issue"(%9) <{chan_name = @KvOut, issue_id = 4 : i64, operandSegmentSizes = array<i32: 0, 0, 0, 1>}> {air.length_bound = 8 : i64} : (index) -> ()
        %10 = "air.channel.put"(%8, %7#1) <{chan_name = @KvOut, operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> {air.device_issue = 4 : i64, id = 3 : i32} : (!air.async.token, memref<8x256xi32, 1 : i32>) -> !air.async.token
        %11 = "air.execute"(%10) ({
          "memref.dealloc"(%7#1) : (memref<8x256xi32, 1 : i32>) -> ()
          "air.execute_terminator"() : () -> ()
        }) : (!air.async.token) -> !air.async.token
        %12 = "air.herd"(%6, %6, %arg10) <{operandSegmentSizes = array<i32: 0, 2, 1>, sym_name = "fwd"}> ({
        ^bb0(%arg11: index, %arg12: index, %arg13: index, %arg14: index, %arg15: i32):
          %13 = "arith.constant"() <{value = 16 : index}> : () -> index
          %14 = "arith.constant"() <{value = 256 : index}> : () -> index
          %15 = "arith.constant"() <{value = 0 : i32}> : () -> i32
          %16 = "arith.constant"() <{value = 1 : index}> : () -> index
          %17 = "arith.constant"() <{value = 0 : index}> : () -> index
          %18:2 = "air.execute"() ({
            %32 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<256xi32, 2 : i32>
            "air.execute_terminator"(%32) : (memref<256xi32, 2 : i32>) -> ()
          }) : () -> (!air.async.token, memref<256xi32, 2 : i32>)
          %19:2 = "air.execute"() ({
            %31 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<256xi32, 2 : i32>
            "air.execute_terminator"(%31) : (memref<256xi32, 2 : i32>) -> ()
          }) : () -> (!air.async.token, memref<256xi32, 2 : i32>)
          %20 = "arith.index_cast"(%arg15) : (i32) -> index
          %21 = "air.wait_all"(%19#0, %18#0) : (!air.async.token, !air.async.token) -> !air.async.token
          %22 = "scf.for"(%17, %20, %16, %21) ({
          ^bb0(%arg16: index, %arg17: !air.async.token):
            %25 = "air.channel.get"(%arg17, %18#1) <{chan_name = @KvOut, operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> {id = 4 : i32} : (!air.async.token, memref<256xi32, 2 : i32>) -> !air.async.token
            %26 = "scf.for"(%17, %14, %13, %25) ({
            ^bb0(%arg18: index, %arg19: !air.async.token):
              %28:2 = "air.execute"(%arg19) ({
                %30 = "vector.transfer_read"(%18#1, %arg18, %15) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (memref<256xi32, 2 : i32>, index, i32) -> vector<16xi32>
                "air.execute_terminator"(%30) : (vector<16xi32>) -> ()
              }) : (!air.async.token) -> (!air.async.token, vector<16xi32>)
              %29 = "air.execute"(%28#0) ({
                "vector.transfer_write"(%28#1, %19#1, %arg18) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (vector<16xi32>, memref<256xi32, 2 : i32>, index) -> ()
                "air.execute_terminator"() : () -> ()
              }) : (!air.async.token) -> !air.async.token
              "scf.yield"(%29) : (!air.async.token) -> ()
            }) : (index, index, index, !air.async.token) -> !air.async.token
            %27 = "air.channel.put"(%26, %19#1) <{chan_name = @YOut, operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> {id = 5 : i32} : (!air.async.token, memref<256xi32, 2 : i32>) -> !air.async.token
            "scf.yield"(%27) : (!air.async.token) -> ()
          }) : (index, index, index, !air.async.token) -> !air.async.token
          %23 = "air.execute"(%22) ({
            "memref.dealloc"(%19#1) : (memref<256xi32, 2 : i32>) -> ()
            "air.execute_terminator"() : () -> ()
          }) : (!air.async.token) -> !air.async.token
          %24 = "air.execute"(%22) ({
            "memref.dealloc"(%18#1) : (memref<256xi32, 2 : i32>) -> ()
            "air.execute_terminator"() : () -> ()
          }) : (!air.async.token) -> !air.async.token
          "air.herd_terminator"() : () -> ()
        }) {id = 3 : i32} : (index, index, i32) -> !air.async.token
        "air.segment_terminator"() : () -> ()
      }) {id = 2 : i32} : (i32) -> !air.async.token
      %4 = "arith.index_cast"(%arg9) : (i32) -> index
      %5 = "air.channel.get"(%arg8, %4) <{chan_name = @YOut, operandSegmentSizes = array<i32: 0, 0, 1, 0, 1, 0>, static_dst_offsets = array<i64: 0, 0>, static_dst_sizes = array<i64: -9223372036854775808, 256>, static_dst_strides = array<i64: 256, 1>}> {id = 6 : i32} : (memref<8x256xi32>, index) -> !air.async.token
      "air.launch_terminator"() : () -> ()
    }) {id = 1 : i32} : (index, index, memref<8x256xi32>, memref<8x256xi32>, i32) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
