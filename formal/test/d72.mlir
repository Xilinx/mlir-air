// Decision D72: an L1 buffer allocated outside a herd is one copy per core when each core writes
// every element it reads before reading it, the cores do not wait for each other (no channel both
// put and got in the herd), each herd taking it reads it, and nothing but deallocs and such
// herds use it. Otherwise it is one buffer the cores share (D46). The cases are in
// Inputs/d72_scratch.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d72_scratch.mlir 2>/dev/null | filecheck %s
// RUN: air-veir run --allow-unregistered-dialect %S/Inputs/d72_scratch.mlir --mem=0:10,11,12,13,14,15,16,17 2>/dev/null | filecheck %s --check-prefix=INTERP

// CHECK-LABEL: @per_core_tile: 13 event(s), 5 buffer(s), 0 race(s)
// CHECK-NEXT:  D72: 1 buffer(s) outside a herd, one copy per core: every copy is written before it is read, so what it holds before is never seen, in every complete execution (proven, Chan.scratch_irrelevant_of_killsOk)
// CHECK-NEXT:  no deadlock

// CHECK-LABEL: @read_before_write: 13 event(s), 3 buffer(s), 2 race(s)
// CHECK-NEXT:  D72: 1 buffer(s) outside a herd shared by its cores: a copy per core is not shown to be written before it is read
// CHECK:       race: WAW on host alloc

// CHECK-LABEL: @herd_to_herd: 15 event(s), 3 buffer(s), 0 race(s)
// CHECK-NEXT:  D72: 1 buffer(s) outside a herd shared by its cores

// CHECK-LABEL: @cores_synchronise: 21 event(s), 5 buffer(s), 2 race(s)
// CHECK-NOT:   D72
// CHECK:       race: WAW on host alloc

// CHECK-LABEL: @read_after_herd: 12 event(s), 3 buffer(s), 1 race(s)
// CHECK-NOT:   D72
// CHECK:       race: WAW on host alloc

// CHECK-LABEL: @write_only:
// CHECK-NEXT:  D72: 1 buffer(s) outside a herd shared by its cores
// CHECK:       race: WAW on host alloc

// INTERP-LABEL: @per_core_tile: {{.*}}%arg1 = [10 : i32, 11 : i32, 12 : i32, 13 : i32, 14 : i32, 15 : i32, 16 : i32, 17 : i32]
// INTERP:       race-free
// INTERP-LABEL: @herd_to_herd: {{.*}}%arg1 = [10 : i32, 11 : i32, 14 : i32, 15 : i32]
// INTERP:       race-free
