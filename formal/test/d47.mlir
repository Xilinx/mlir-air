// Decision D47: an L1 buffer allocated outside a herd that more than one core uses at the same
// elements is invalid IR: it is one buffer (D46), and the cores race on it. (D72, which gave each
// core a copy of such a buffer, is withdrawn.) The cases are in Inputs/d47_scratch.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d47_scratch.mlir 2>/dev/null | filecheck %s
// RUN: air-veir run --allow-unregistered-dialect %S/Inputs/d47_scratch.mlir --mem=0:10,11,12,13,14,15,16,17 2>/dev/null | filecheck %s --check-prefix=INTERP

// CHECK-LABEL: @per_core_tile: 13 event(s), 3 buffer(s), 2 race(s)
// CHECK-NOT:   D72
// CHECK:       race: WA{{.}} on host alloc

// CHECK-LABEL: @read_before_write: 13 event(s), 3 buffer(s), 2 race(s)
// CHECK:       race: WAW on host alloc

// CHECK-LABEL: @herd_to_herd: 15 event(s), 3 buffer(s), 0 race(s)

// CHECK-LABEL: @cores_synchronise: 21 event(s), 5 buffer(s), 2 race(s)
// CHECK:       race: WA{{.}} on host alloc

// CHECK-LABEL: @read_after_herd: 12 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAW on host alloc

// CHECK-LABEL: @write_only: 11 event(s), 2 buffer(s), 1 race(s)
// CHECK:       race: WAW on host alloc

// INTERP-LABEL: @per_core_tile:
// INTERP-NEXT:  races (see `races`)
// INTERP-LABEL: @herd_to_herd: {{.*}}%arg1 = [10 : i32, 11 : i32, 14 : i32, 15 : i32]
// INTERP-NEXT:  race-free
