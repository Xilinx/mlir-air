// Decision D88: vector.transfer_read reads its memref and writes none (upstream
// MemoryEffects::Read), so two reads of one buffer do not race; a read and a store still do.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d88_transfer_read.mlir 2>/dev/null | filecheck %s

// CHECK: @two_reads: 3 event(s), 1 buffer(s), 0 race(s)
// CHECK: @read_and_store: 2 event(s), 1 buffer(s), 1 race(s)
// CHECK: race: WAR on %arg0
