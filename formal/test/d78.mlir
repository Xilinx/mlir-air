// Decision D78: herds of one name are phases of one herd, on the same cores. An L1 buffer allocated
// outside them, used only by them, is one copy per core (when D72's conditions hold over all the
// phases) that a core keeps from one phase to the next. The cases are in
// Inputs/d78_herd_phases.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d78_herd_phases.mlir 2>/dev/null | filecheck %s
// RUN: air-veir run --allow-unregistered-dialect --mem=0:10,11,12,13,14,15,16,17 %S/Inputs/d78_herd_phases.mlir 2>/dev/null | filecheck %s --check-prefix=INTERP

// CHECK-LABEL: @phases: 9 event(s), 5 buffer(s), 0 race(s)
// CHECK-NEXT:  D72: 1 buffer(s) outside a herd, one copy per core
// Two names, two herds: one buffer the cores share.
// CHECK-LABEL: @two_names: 9 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAW on alloc in event 0
// The second phase does not wait for the first: across an async herd only tokens order (D39).
// CHECK-LABEL: @phases_unordered:
// CHECK-SAME:  race(s)
// CHECK:       race:
// CHECK-LABEL: @read_first: 7 event(s), 2 buffer(s), 2 race(s)

// Each core's state goes from %in to %out through its own copy.
// INTERP-LABEL: @phases: {{.*}}%arg1 = [10 : i32, 11 : i32, 12 : i32, 13 : i32, 14 : i32, 15 : i32, 16 : i32, 17 : i32]
// INTERP-NEXT:  D72: 1 buffer(s) outside a herd, one copy per core
// INTERP-NEXT:  race-free
