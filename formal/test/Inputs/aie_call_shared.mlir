"builtin.module"() ({
  "aie.device"() <{device = 8 : i32, sym_name = "h"}> ({
    %7 = "aie.tile"() <{col = 0 : i32, row = 2 : i32}> : () -> index
    %8 = "aie.tile"() <{col = 1 : i32, row = 2 : i32}> : () -> index
    %9 = "aie.buffer"(%8) <{aligned = true, sym_name = "buf1"}> : (index) -> memref<16xi32, 2 : i32>
    %10 = "aie.buffer"(%7) <{aligned = true, sym_name = "buf0"}> : (index) -> memref<16xi32, 2 : i32>
    %11 = "aie.core"(%8) <{stack_size = 2048 : i32}> ({
      %22 = "arith.constant"() <{value = 7 : i32}> : () -> i32
      %23 = "arith.constant"() <{value = 16 : index}> : () -> index
      %24 = "arith.constant"() <{value = 0 : index}> : () -> index
      %25 = "arith.constant"() <{value = 1 : index}> : () -> index
      "cf.br"()[^bb1] : () -> ()
    ^bb1:  // pred: ^bb0
      "cf.br"()[^bb2] : () -> ()
    ^bb2:  // pred: ^bb1
      %26 = "memref.memory_space_cast"(%9) : (memref<16xi32, 2 : i32>) -> memref<16xi32>
      "func.call"(%26) <{callee = @__air_core_compute_shared_0}> : (memref<16xi32>) -> ()
      "aie.end"() : () -> ()
    }) {air.herd_local_id = array<i64: 1, 0>, air.herd_name = "h", air.herd_size = array<i64: 2, 1>} : (index) -> index
    %12 = "aie.core"(%7) <{stack_size = 2048 : i32}> ({
      %17 = "arith.constant"() <{value = 7 : i32}> : () -> i32
      %18 = "arith.constant"() <{value = 16 : index}> : () -> index
      %19 = "arith.constant"() <{value = 1 : index}> : () -> index
      %20 = "arith.constant"() <{value = 0 : index}> : () -> index
      "cf.br"()[^bb1] : () -> ()
    ^bb1:  // pred: ^bb0
      "cf.br"()[^bb2] : () -> ()
    ^bb2:  // pred: ^bb1
      %21 = "memref.memory_space_cast"(%10) : (memref<16xi32, 2 : i32>) -> memref<16xi32>
      "func.call"(%21) <{callee = @__air_core_compute_shared_0}> : (memref<16xi32>) -> ()
      "aie.end"() : () -> ()
    }) {air.herd_local_id = array<i64: 0, 0>, air.herd_name = "h", air.herd_size = array<i64: 2, 1>} : (index) -> index
    "func.func"() <{function_type = (memref<16xi32>) -> (), sym_name = "__air_core_compute_shared_0", sym_visibility = "private"}> ({
    ^bb0(%arg5: memref<16xi32>):
      %13 = "arith.constant"() <{value = 0 : index}> : () -> index
      %14 = "arith.constant"() <{value = 16 : index}> : () -> index
      %15 = "arith.constant"() <{value = 1 : index}> : () -> index
      %16 = "arith.constant"() <{value = 7 : i32}> : () -> i32
      "scf.for"(%13, %14, %15) ({
      ^bb0(%arg6: index):
        "memref.store"(%16, %arg5, %arg6) : (i32, memref<16xi32>, index) -> ()
        "scf.yield"() : () -> ()
      }) {loop_annotation = #llvm.loop_annotation<mustProgress = true>} : (index, index, index) -> ()
      "func.return"() : () -> ()
    }) {llvm.always_inline, llvm.linkage = #llvm.linkage<internal>} : () -> ()
    "aie.end"() : () -> ()
  }) {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} : () -> ()
  "airrt.module_metadata"() ({
    "airrt.segment_metadata"() <{sym_name = "h"}> ({
      "airrt.herd_metadata"() <{sym_name = "h"}> {dma_allocations = [], loc_x = 0 : i64, loc_y = 2 : i64, size_x = 2 : i64, size_y = 1 : i64} : () -> ()
      "airrt.segment_metadata_terminator"() : () -> ()
    }) : () -> ()
    "airrt.module_metadata_terminator"() : () -> ()
  }) : () -> ()
  "func.func"() <{function_type = () -> (), sym_name = "herd_uniform"}> ({
    %0 = "arith.constant"() <{value = 2 : index}> : () -> index
    %1 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.herd"(%0, %1) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
    ^bb0(%arg0: index, %arg1: index, %arg2: index, %arg3: index):
      %2 = "arith.constant"() <{value = 0 : index}> : () -> index
      %3 = "arith.constant"() <{value = 16 : index}> : () -> index
      %4 = "arith.constant"() <{value = 1 : index}> : () -> index
      %5 = "arith.constant"() <{value = 7 : i32}> : () -> i32
      %6 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<16xi32, 2 : i32>
      "scf.for"(%2, %3, %4) ({
      ^bb0(%arg4: index):
        "memref.store"(%5, %6, %arg4) : (i32, memref<16xi32, 2 : i32>, index) -> ()
        "scf.yield"() : () -> ()
      }) : (index, index, index) -> ()
      "memref.dealloc"(%6) : (memref<16xi32, 2 : i32>) -> ()
      "air.herd_terminator"() : () -> ()
    }) {x_loc = 0 : i32, y_loc = 2 : i32} : (index, index) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
