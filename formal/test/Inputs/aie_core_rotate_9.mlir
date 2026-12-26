// A core rotating the addresses of 9 buffers through an scf.for's iteration arguments, storing through
// the last one: every compilation of the body adds one buffer to what each argument may point to.
"builtin.module"() ({
  "aie.device"() <{device = 3 : i32, sym_name = "h"}> ({
    %t = "aie.tile"() <{col = 2 : i32, row = 3 : i32}> : () -> index
    %b0 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf0"}> : (index) -> memref<4xi32, 2>
    %b1 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf1"}> : (index) -> memref<4xi32, 2>
    %b2 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf2"}> : (index) -> memref<4xi32, 2>
    %b3 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf3"}> : (index) -> memref<4xi32, 2>
    %b4 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf4"}> : (index) -> memref<4xi32, 2>
    %b5 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf5"}> : (index) -> memref<4xi32, 2>
    %b6 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf6"}> : (index) -> memref<4xi32, 2>
    %b7 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf7"}> : (index) -> memref<4xi32, 2>
    %b8 = "aie.buffer"(%t) <{aligned = true, sym_name = "buf8"}> : (index) -> memref<4xi32, 2>
    %core = "aie.core"(%t) ({
      %c0 = "arith.constant"() <{value = 0 : index}> : () -> index
      %c1 = "arith.constant"() <{value = 1 : index}> : () -> index
      %cn = "arith.constant"() <{value = 9 : index}> : () -> index
      %v = "arith.constant"() <{value = 7 : i32}> : () -> i32
      %p0 = "memref.extract_aligned_pointer_as_index"(%b0) : (memref<4xi32, 2>) -> index
      %p1 = "memref.extract_aligned_pointer_as_index"(%b1) : (memref<4xi32, 2>) -> index
      %p2 = "memref.extract_aligned_pointer_as_index"(%b2) : (memref<4xi32, 2>) -> index
      %p3 = "memref.extract_aligned_pointer_as_index"(%b3) : (memref<4xi32, 2>) -> index
      %p4 = "memref.extract_aligned_pointer_as_index"(%b4) : (memref<4xi32, 2>) -> index
      %p5 = "memref.extract_aligned_pointer_as_index"(%b5) : (memref<4xi32, 2>) -> index
      %p6 = "memref.extract_aligned_pointer_as_index"(%b6) : (memref<4xi32, 2>) -> index
      %p7 = "memref.extract_aligned_pointer_as_index"(%b7) : (memref<4xi32, 2>) -> index
      %p8 = "memref.extract_aligned_pointer_as_index"(%b8) : (memref<4xi32, 2>) -> index
      %r:9 = "scf.for"(%c0, %cn, %c1, %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7, %p8) ({
      ^bb0(%iv: index, %a0: index, %a1: index, %a2: index, %a3: index, %a4: index, %a5: index, %a6: index, %a7: index, %a8: index):
        %w = "arith.index_cast"(%a8) : (index) -> i64
        %q = "llvm.inttoptr"(%w) : (i64) -> !llvm.ptr
        "llvm.store"(%v, %q) <{ordering = 0 : i64}> : (i32, !llvm.ptr) -> ()
        "scf.yield"(%a1, %a2, %a3, %a4, %a5, %a6, %a7, %a8, %a0) : (index, index, index, index, index, index, index, index, index) -> ()
      }) : (index, index, index, index, index, index, index, index, index, index, index, index) -> (index, index, index, index, index, index, index, index, index)
      "aie.end"() : () -> ()
    }) : (index) -> index
    "aie.end"() : () -> ()
  }) : () -> ()
}) : () -> ()
