// Real AIR test inputs, printed generically by air-opt, survive two trips through VeIR
// (`air-veir print`) with their tokens, dependency operands, regions and discardable attributes
// intact. Every air operation is unregistered in VeIR; the MLIR syntax VeIR's parser does not
// read is rewritten before it parses and back after it prints (formal/AirFormal/Syntax.lean).
// Re-verification by air-opt itself is in air-integration.sh.

// RUN: air-veir print %S/fixture_air_execute.mlir.in > %t.exec.mlir
// RUN: air-veir print %t.exec.mlir | filecheck %s --check-prefix=EXEC
// RUN: air-veir print %S/fixture_air_wait_async.mlir.in > %t.wait.mlir
// RUN: air-veir print %t.wait.mlir | filecheck %s --check-prefix=WAIT
// RUN: air-veir print %S/fixture_prune_redundant_edges.mlir.in > %t.prune.mlir
// RUN: air-veir print %t.prune.mlir | filecheck %s --check-prefix=PRUNE

// EXEC:      %[[A:[^ ]+]]:2 = "air.execute"() ({
// EXEC:        "air.execute_terminator"(%{{.*}}) : (index) -> ()
// EXEC-NEXT: }) : () -> (!air.async.token, index)
// EXEC-NEXT: %[[E:[^ ]+]] = "air.wait_all"() : () -> !air.async.token
// EXEC-NEXT: "air.execute"(%[[E]]) ({
// EXEC:      }) {"foo" = "bar"} : (!air.async.token) -> !air.async.token
// EXEC:      %[[B:[^ ]+]]:2 = "air.execute"() ({
// EXEC:      }) {"id" = 1 : i64} : () -> (!air.async.token, index)
// EXEC:      "air.execute"(%[[E]], %[[B]]#0) ({
// EXEC:      }) : (!air.async.token, !air.async.token) -> (!air.async.token, index, i32)

// WAIT:      "air.wait_all"() : () -> ()
// WAIT-NEXT: %[[W0:[^ ]+]] = "air.wait_all"() : () -> !air.async.token
// WAIT-NEXT: %[[W1:[^ ]+]] = "air.wait_all"(%[[W0]]) : (!air.async.token) -> !air.async.token
// WAIT-NEXT: %[[W2:[^ ]+]] = "air.wait_all"(%[[W0]], %[[W1]]) : (!air.async.token, !air.async.token) -> !air.async.token
// WAIT-NEXT: "func.return"(%[[W2]]) : (!air.async.token) -> ()

// PRUNE:     "func.func"() <{"function_type" = (memref<1024xi32>) -> (), "sym_name" = "foo"}>
// PRUNE:     "air.launch"(%{{.*}}) <{"operandSegmentSizes" = array<i32: 0, 2, 1>}>
// PRUNE:     %[[ALLOC:[^ ]+]]:2 = "air.execute"() ({
// PRUNE:       "memref.alloc"() <{"operandSegmentSizes" = array<i32: 0, 0>}> : () -> memref<512xi32>
// PRUNE:     "air.dma_memcpy_nd"(%[[ALLOC]]#0, %[[ALLOC]]#1, {{.*}}"static_src_offsets" = array<i64: -9223372036854775808>
// PRUNE:     "air.herd"(
// PRUNE:     }) {"id" = 4 : i32} : (!air.async.token, !air.async.token) -> !air.async.token
// PRUNE:     "air.herd_terminator"() : () -> ()
// PRUNE:     {"id" = 3 : i32} : (index, index, memref<1024xi32>) -> !air.async.token

