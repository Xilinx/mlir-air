// D90: one core writes a buffer allocated outside the herd, the other reads it, two trips;
// tokens %full (init 0) and %empty (init 1) bound to the buffer hand it over each trip.
"builtin.module"() ({
  "func.func"() <{function_type = (memref<16xi32, 2 : i32>) -> (), sym_name = "produce", sym_visibility = "private"}> ({
  }) {link_with = "k.o"} : () -> ()
  "func.func"() <{function_type = (memref<16xi32, 2 : i32>, memref<16xi32, 2 : i32>) -> (), sym_name = "consume", sym_visibility = "private"}> ({
  }) {link_with = "k.o"} : () -> ()
  "func.func"() <{function_type = (memref<2x16xi32>) -> (), sym_name = "pc"}> ({
  ^bb0(%arg0: memref<2x16xi32>):
    "air.launch"(%arg0) <{operandSegmentSizes = array<i32: 0, 0, 1>}> ({
    ^bb0(%arg1: memref<2x16xi32>):
      "air.segment"(%arg1) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "s"}> ({
      ^bb0(%arg2: memref<2x16xi32>):
        %0 = "arith.constant"() <{value = 1 : index}> : () -> index
        %1 = "arith.constant"() <{value = 2 : index}> : () -> index
        %2 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
        %3 = "air.token.alloc"(%2) <{init = 0 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        %4 = "air.token.alloc"(%2) <{init = 1 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        "air.herd"(%0, %1, %2, %arg2, %3, %4) <{operandSegmentSizes = array<i32: 0, 2, 4>, sym_name = "h"}> ({
        ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: memref<16xi32, 2 : i32>, %arg8: memref<2x16xi32>, %arg9: !air.token, %arg10: !air.token):
          %5 = "arith.constant"() <{value = 0 : index}> : () -> index
          %6 = "arith.constant"() <{value = 1 : index}> : () -> index
          %7 = "arith.constant"() <{value = 2 : index}> : () -> index
          %8 = "arith.constant"() <{value = 16 : index}> : () -> index
          %9 = "arith.cmpi"(%arg4, %5) <{predicate = 0 : i64}> : (index, index) -> i1
          "scf.if"(%9) ({
            "scf.for"(%5, %7, %6) ({
            ^bb0(%arg12: index):
              "air.token.acquire"(%arg10) <{amount = 1 : i64}> : (!air.token) -> ()
              "func.call"(%arg7) <{callee = @produce}> : (memref<16xi32, 2 : i32>) -> ()
              "air.token.release"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }, {
            "scf.for"(%5, %7, %6) ({
            ^bb0(%arg11: index):
              "air.token.acquire"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              %10 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
              "func.call"(%arg7, %10) <{callee = @consume}> : (memref<16xi32, 2 : i32>, memref<16xi32, 2 : i32>) -> ()
              "air.token.release"(%arg10) <{amount = 1 : i64}> : (!air.token) -> ()
              "air.dma_memcpy_nd"(%arg8, %arg11, %5, %6, %8, %8, %6, %10) <{operandSegmentSizes = array<i32: 0, 1, 2, 2, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_dst_strides = array<i64: -9223372036854775808, -9223372036854775808>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<2x16xi32>, index, index, index, index, index, index, memref<16xi32, 2 : i32>) -> ()
              "memref.dealloc"(%10) : (memref<16xi32, 2 : i32>) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<16xi32, 2 : i32>, memref<2x16xi32>, !air.token, !air.token) -> ()
        "memref.dealloc"(%2) : (memref<16xi32, 2 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<2x16xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (memref<2x16xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

