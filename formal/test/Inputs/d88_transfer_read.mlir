// Two air.executes read one buffer with vector.transfer_read, then a third writes it: the reads do
// not race (D88). A transfer_read and a store left unordered on one buffer still race.
"builtin.module"() ({
  "func.func"() <{function_type = (memref<16xbf16>) -> (), sym_name = "two_reads"}> ({
  ^bb0(%arg1: memref<16xbf16>):
    %5 = "arith.constant"() <{value = 0 : index}> : () -> index
    %6 = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16
    %7:2 = "air.execute"() ({
      %12 = "vector.transfer_read"(%arg1, %5, %6) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (memref<16xbf16>, index, bf16) -> vector<16xbf16>
      "air.execute_terminator"(%12) : (vector<16xbf16>) -> ()
    }) : () -> (!air.async.token, vector<16xbf16>)
    %8:2 = "air.execute"() ({
      %11 = "vector.transfer_read"(%arg1, %5, %6) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (memref<16xbf16>, index, bf16) -> vector<16xbf16>
      "air.execute_terminator"(%11) : (vector<16xbf16>) -> ()
    }) : () -> (!air.async.token, vector<16xbf16>)
    %9 = "air.execute"(%7#0, %8#0) ({
      %10 = "arith.addf"(%7#1, %8#1) <{fastmath = #arith.fastmath<none>}> : (vector<16xbf16>, vector<16xbf16>) -> vector<16xbf16>
      "vector.transfer_write"(%10, %arg1, %5) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (vector<16xbf16>, memref<16xbf16>, index) -> ()
      "air.execute_terminator"() : () -> ()
    }) : (!air.async.token, !air.async.token) -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = (memref<16xbf16>) -> (), sym_name = "read_and_store"}> ({
  ^bb0(%arg0: memref<16xbf16>):
    %0 = "arith.constant"() <{value = 0 : index}> : () -> index
    %1 = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16
    %2:2 = "air.execute"() ({
      %4 = "vector.transfer_read"(%arg0, %0, %1) <{in_bounds = [true], operandSegmentSizes = array<i32: 1, 1, 1, 0>, permutation_map = affine_map<(d0) -> (d0)>}> : (memref<16xbf16>, index, bf16) -> vector<16xbf16>
      "air.execute_terminator"(%4) : (vector<16xbf16>) -> ()
    }) : () -> (!air.async.token, vector<16xbf16>)
    %3 = "air.execute"() ({
      "memref.store"(%1, %arg0, %0) : (bf16, memref<16xbf16>, index) -> ()
      "air.execute_terminator"() : () -> ()
    }) : () -> !air.async.token
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
