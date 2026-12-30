// D90 with control flow an event decides (D59): the writer releases %full inside a branch on a value
// an air.execute computes. The release is instantiated once the branch is decided.
"builtin.module"() ({
  "func.func"() <{function_type = (memref<16xi32>) -> (), sym_name = "branch"}> ({
  ^bb0(%arg0: memref<16xi32>):
    "air.launch"(%arg0) <{operandSegmentSizes = array<i32: 0, 0, 1>}> ({
    ^bb0(%arg1: memref<16xi32>):
      "air.segment"(%arg1) <{operandSegmentSizes = array<i32: 0, 0, 1>, sym_name = "s"}> ({
      ^bb0(%arg2: memref<16xi32>):
        %0 = "arith.constant"() <{value = 1 : index}> : () -> index
        %1 = "arith.constant"() <{value = 2 : index}> : () -> index
        %2 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
        %3 = "air.token.alloc"(%2) <{init = 0 : i64}> : (memref<16xi32, 2 : i32>) -> !air.token
        "air.herd"(%0, %1, %2, %arg2, %3) <{operandSegmentSizes = array<i32: 0, 2, 3>, sym_name = "h"}> ({
        ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: memref<16xi32, 2 : i32>, %arg8: memref<16xi32>, %arg9: !air.token):
          %4 = "arith.constant"() <{value = 0 : index}> : () -> index
          %5 = "arith.constant"() <{value = 1 : index}> : () -> index
          %6 = "arith.constant"() <{value = 16 : index}> : () -> index
          %7 = "arith.constant"() <{value = 7 : i32}> : () -> i32
          %8 = "arith.cmpi"(%arg4, %4) <{predicate = 0 : i64}> : (index, index) -> i1
          "scf.if"(%8) ({
            %11:2 = "air.execute"() ({
              %13 = "arith.constant"() <{value = 1 : index}> : () -> index
              "air.execute_terminator"(%13) : (index) -> ()
            }) : () -> (!air.async.token, index)
            "air.wait_all"(%11#0) : (!air.async.token) -> ()
            %12 = "arith.cmpi"(%11#1, %5) <{predicate = 0 : i64}> : (index, index) -> i1
            "scf.if"(%12) ({
              "scf.for"(%4, %6, %5) ({
              ^bb0(%arg11: index):
                "memref.store"(%7, %arg7, %arg11) : (i32, memref<16xi32, 2 : i32>, index) -> ()
                "scf.yield"() : () -> ()
              }) : (index, index, index) -> ()
              "air.token.release"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
              "scf.yield"() : () -> ()
            }, {
            }) : (i1) -> ()
            "scf.yield"() : () -> ()
          }, {
            "air.token.acquire"(%arg9) <{amount = 1 : i64}> : (!air.token) -> ()
            %9 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
            "scf.for"(%4, %6, %5) ({
            ^bb0(%arg10: index):
              %10 = "memref.load"(%arg7, %arg10) : (memref<16xi32, 2 : i32>, index) -> i32
              "memref.store"(%10, %9, %arg10) : (i32, memref<16xi32, 2 : i32>, index) -> ()
              "scf.yield"() : () -> ()
            }) : (index, index, index) -> ()
            "air.dma_memcpy_nd"(%arg8, %9) <{operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (memref<16xi32>, memref<16xi32, 2 : i32>) -> ()
            "memref.dealloc"(%9) : (memref<16xi32, 2 : i32>) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index, memref<16xi32, 2 : i32>, memref<16xi32>, !air.token) -> ()
        "memref.dealloc"(%2) : (memref<16xi32, 2 : i32>) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<16xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (memref<16xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()

