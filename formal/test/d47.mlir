// Decision D47: an L1 buffer allocated outside a herd is one buffer (D46). Cores that touch a common
// element of it, one of them writing, unordered by tokens (D82), race: the program is invalid. (D72,
// which gave each core a copy of such a buffer, is withdrawn.) Which cores can share an L1 at all is
// the device's part of D47, not checked here. The cases are in Inputs/d47_scratch.air.mlir.src.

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
