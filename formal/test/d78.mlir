// Decision D78: herds of one name are phases of one herd, on the same cores. An L1 buffer allocated
// outside them is one buffer (D46): state a core keeps from one phase to the next is its slice of
// it, taken by tile index; a buffer every core uses whole is shared, and the cores race on it. The
// cases are in Inputs/d78_herd_phases.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d78_herd_phases.mlir 2>/dev/null | filecheck %s
// RUN: air-veir run --allow-unregistered-dialect --mem=0:10,11,12,13,14,15,16,17 %S/Inputs/d78_herd_phases.mlir 2>/dev/null | filecheck %s --check-prefix=INTERP

// Every core uses the whole buffer: one buffer, and the cores race (D47).
// CHECK-LABEL: @phases: 9 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAW on alloc in event 0
// Two names, two herds: one buffer the cores share.
// CHECK-LABEL: @two_names: 9 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAW on alloc in event 0
// The second phase does not wait for the first: across an async herd only tokens order (D39).
// CHECK-LABEL: @phases_unordered:
// CHECK-SAME:  race(s)
// CHECK:       race:
// CHECK-LABEL: @read_first: 7 event(s), 2 buffer(s), 2 race(s)
// Each core keeps its row of the buffer from phase to phase.
// CHECK-LABEL: @phases_partitioned: 9 event(s), 3 buffer(s), 0 race(s)

// INTERP-LABEL: @phases:
// INTERP-NEXT:  races (see `races`)
// Each core's state goes from %in to %out through its row.
// INTERP-LABEL: @phases_partitioned: {{.*}}%arg1 = [10 : i32, 11 : i32, 12 : i32, 13 : i32, 14 : i32, 15 : i32, 16 : i32, 17 : i32]
// INTERP-NEXT:  race-free
