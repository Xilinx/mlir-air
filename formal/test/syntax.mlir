// MLIR syntax VeIR's parser does not read is rewritten before it parses and back after it prints
// (AirFormal/Syntax.lean): an untyped integer in an array or a dictionary becomes an i64, an i1
// array keeps `true`/`false`, and memref types and affine maps round-trip unchanged. What is
// inside a string, a dense attribute or another dense array is left alone. Printing twice gives
// the same text.

// RUN: air-veir print %s > %t.1.mlir
// RUN: filecheck %s < %t.1.mlir
// RUN: air-veir print %t.1.mlir > %t.2.mlir
// RUN: cmp %t.1.mlir %t.2.mlir

// CHECK: "air.channel"() <{"size" = [1 : i64, 1 : i64], "sym_name" = "c0"}> {"broadcast_shape" = [1 : i64, 1 : index, -4 : index], "dims" = {"n" = 2 : i64, "w" = [3 : i64, 16 : i64]}}
// CHECK: "function_type" = (memref<4x?xf32, strided<[?, 1], offset: ?>, 2 : i32>, memref<8xi32>) -> ()
// CHECK: "map" = affine_map<(d0)[s0] -> (d0 * 2 + s0, d0 floordiv 4)>
// CHECK: "condition" = affine_set<(d0) : (d0 >= 0, -d0 + 9 >= 0, d0 - 3 == 0)>
// CHECK-SAME: : (index) -> ()
// CHECK: "dense" = dense<[1, 2]> : tensor<2xi32>, "ints" = array<i32: 1, -2>, "note" = "memref<4xi32> and affine_map<(d0) -> (d0)> in a string, [1, 2]", "scalable" = array<i1: false, true>

"builtin.module"() ({
  "air.channel"() <{size = [1, 1], sym_name = "c0"}> {broadcast_shape = [1, 1 : index, -4 : index], dims = {n = 2, w = [3, 0x10]}} : () -> ()
  "func.func"() <{function_type = (memref<4x?xf32, strided<[?, 1], offset: ?>, 2 : i32>, memref<8xi32>) -> (), sym_name = "f"}> ({
  ^bb0(%arg0: memref<4x?xf32, strided<[?, 1], offset: ?>, 2 : i32>, %arg1: memref<8xi32>):
    %c0 = "arith.constant"() <{value = 0 : index}> : () -> index
    %0 = "test.apply"(%c0) <{map = affine_map<(d0)[s0] -> (d0 * 2 + s0, d0 floordiv 4)>}> : (index) -> index
    "test.if"(%c0) <{condition = affine_set<(d0) : (d0 >= 0, -d0 + 9 >= 0, d0 - 3 == 0)>}> : (index) -> ()
    "test.flags"() {scalable = array<i1: false, true>, ints = array<i32: 1, -2>, dense = dense<[1, 2]> : tensor<2xi32>, note = "memref<4xi32> and affine_map<(d0) -> (d0)> in a string, [1, 2]"} : () -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
