// Inputs/d90_handoff.mlir on three cores: two readers acquire %full with no order between them.
"builtin.module"() ({
  "func.func"() <{function_type = (memref<16xi32, 2 : i32>) -> (), sym_name = "produce", sym_visibility = "private"}> ({
  }) {link_with = "k.o"} : () -> ()
  "func.func"() <{function_type = (memref<16xi32, 2 : i32>, memref<16xi32, 2 : i32>) -> (), sym_name = "consume", sym_visibility = "private"}> ({
  }) {link_with = "k.o"} : () -> ()
  "func.func"() <{function_type = (memref<4x16xi32>) -> (), sym_name = "pc"}> ({
  ^bb0(%arg0: memref<4x16xi32>):
    "air.launch"(%arg0) <{operandSegmentSizes = array<i32: 0, 0, 1>}> ({
    ^bb0(%arg1: memref<4x16xi32>):
      "air.segment"(%arg1) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "s"}> ({
      ^bb0(%arg2: memref<4x16xi32>):
        %0 = "arith.constant"() <{value = 1 : index}> : () -> index
        %1 = "arith.constant"() <{value = 2 : index}> : () -> index
        %2 = "arith.constant"() <{value = 3 : index}> : () -> index
        %3 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
        %4 = "air.token.alloc"(%3) <{init = 0 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        %5 = "air.token.alloc"(%3) <{init = 1 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        "air.herd"(%0, %2, %3, %arg2, %4, %5) <{operandSegmentSizes = array<i32: 0, 2, 4>, sym_name = "h"}> ({
        ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: memref<16xi32, 2 : i32>, %arg8: memref<4x16xi32>, %arg9: !air.token, %arg10: !air.token):
          %6 = "arith.constant"() <{value = 0 : index}> : () -> index
          %7 = "arith.constant"() <{value = 1 : index}> : () -> index
          %8 = "arith.constant"() <{value = 2 : index}> : () -> index
          %9 = "arith.constant"() <{value = 16 : index}> : () -> index
          %10 = "arith.cmpi"(%arg4, %6) <{predicate = 0 : i64}> : (index, index) -> i1
          "scf.if"(%10) ({
            "scf.for"(%6, %8, %7) ({
            ^bb0(%arg12: index):
              "air.token.acquire"(%arg10) <{amount = 1 : i64}> : (!air.token) -> ()
              "func.call"(%arg7) <{callee = @produce}> : (memref<16xi32, 2 : i32>) -> ()
              "air.token.release"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }, {
            "scf.for"(%6, %8, %7) ({
            ^bb0(%arg11: index):
              "air.token.acquire"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              %11 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
              "func.call"(%arg7, %11) <{callee = @consume}> : (memref<16xi32, 2 : i32>, memref<16xi32, 2 : i32>) -> ()
              "air.token.release"(%arg10) <{amount = 1 : i64}> : (!air.token) -> ()
              "air.dma_memcpy_nd"(%arg8, %arg11, %6, %7, %9, %9, %7, %11) <{operandSegmentSizes = array<i32: 0, 1, 2, 2, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<4x16xi32>, index, index, index, index, index, index, memref<16xi32, 2 : i32>) -> ()
              "memref.dealloc"(%11) : (memref<16xi32, 2 : i32>) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<16xi32, 2 : i32>, memref<4x16xi32>, !air.token, !air.token) -> ()
        "memref.dealloc"(%3) : (memref<16xi32, 2 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4x16xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (memref<4x16xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

