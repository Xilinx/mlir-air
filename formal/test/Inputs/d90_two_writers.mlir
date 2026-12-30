// D90: two cores write a half of a buffer each; one of them then sends the whole buffer through a
// channel (a DMA reading it), after the other's half is written (%full), and before that half is
// written again (%empty).
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [], sym_name = "out"}> : () -> ()
  "func.func"() <{function_type = (memref<8xi32, strided<[1], offset: ?>, 2 : i32>) -> (), sym_name = "flush", sym_visibility = "private"}> ({
  }) {link_with = "k.o"} : () -> ()
  "func.func"() <{function_type = (memref<2x16xi32>) -> (), sym_name = "two_w"}> ({
  ^bb0(%arg0: memref<2x16xi32>):
    "air.launch"(%arg0) <{operandSegmentSizes = array<i32: 0, 0, 1>}> ({
    ^bb0(%arg1: memref<2x16xi32>):
      %0 = "arith.constant"() <{value = 0 : index}> : () -> index
      %1 = "arith.constant"() <{value = 1 : index}> : () -> index
      %2 = "arith.constant"() <{value = 16 : index}> : () -> index
      "air.segment"() <{operandSegmentSizes = array<i32: 0, 0, 0>, sym_name = "s"}> ({
        %3 = "arith.constant"() <{value = 1 : index}> : () -> index
        %4 = "arith.constant"() <{value = 2 : index}> : () -> index
        %5 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
        %6 = "air.token.alloc"(%5) <{init = 0 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        %7 = "air.token.alloc"(%5) <{init = 1 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        "air.herd"(%3, %4, %5, %6, %7) <{operandSegmentSizes = array<i32: 0, 2, 3>, sym_name = "h"}> ({
        ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: memref<16xi32, 2 : i32>, %arg8: !air.token, %arg9: !air.token):
          %8 = "arith.constant"() <{value = 0 : index}> : () -> index
          %9 = "arith.constant"() <{value = 1 : index}> : () -> index
          %10 = "arith.constant"() <{value = 2 : index}> : () -> index
          %11 = "arith.constant"() <{value = 8 : index}> : () -> index
          %12 = "arith.cmpi"(%arg4, %8) <{predicate = 0 : i64}> : (index, index) -> i1
          "scf.if"(%12) ({
            "scf.for"(%8, %10, %9) ({
            ^bb0(%arg11: index):
              %14 = "memref.subview"(%arg7, %8) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: -9223372036854775808>, static_sizes = array<i64: 8>, static_strides = array<i64: 1>}> : (memref<16xi32, 2 : i32>, index) -> memref<8xi32, strided<[1], offset: ?>, 2 : i32>
              "func.call"(%14) <{callee = @flush}> : (memref<8xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
              "air.token.acquire"(%arg8) <{amount = 1 : i64}> : (!air.token) -> ()
              "air.channel.put"(%arg7) <{chan_name = @out, operandSegmentSizes = array<i32: 0, 0, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<16xi32, 2 : i32>) -> ()
              "air.token.release"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }, {
            "scf.for"(%8, %10, %9) ({
            ^bb0(%arg10: index):
              "air.token.acquire"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              %13 = "memref.subview"(%arg7, %11) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: -9223372036854775808>, static_sizes = array<i64: 8>, static_strides = array<i64: 1>}> : (memref<16xi32, 2 : i32>, index) -> memref<8xi32, strided<[1], offset: ?>, 2 : i32>
              "func.call"(%13) <{callee = @flush}> : (memref<8xi32, strided<[1], offset: ?>, 2 : i32>) -> ()
              "air.token.release"(%arg8) <{amount = 1 : i64}> : (!air.token) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<16xi32, 2 : i32>, !air.token, !air.token) -> ()
        "memref.dealloc"(%5) : (memref<16xi32, 2 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : () -> ()
      "scf.for"(%0, %1, %1) ({
      ^bb0(%arg2: index):
        "air.channel.get"(%arg1, %0, %0, %1, %2, %2, %1) <{chan_name = @out, operandSegmentSizes = array<i32: 0, 0, 1, 2, 2, 2>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<2x16xi32>, index, index, index, index, index, index) -> ()
        "air.channel.get"(%arg1, %1, %0, %1, %2, %2, %1) <{chan_name = @out, operandSegmentSizes = array<i32: 0, 0, 1, 2, 2, 2>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<2x16xi32>, index, index, index, index, index, index) -> ()
        "scf.yield"() : () -> ()
      }) : (index, index, index) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (memref<2x16xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

