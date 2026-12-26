// Decision D80: the iterations of scf.parallel, scf.forall and affine.parallel may run in any order,
// one at a time or overlapping (upstream's meaning). Running them one at a time in an order makes
// each iteration wait for the blocking ops of those before it (`Chan.serialize`). The cases are in
// Inputs/d80_permutable.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d80_permutable.mlir 2>/dev/null | filecheck %s

// CHECK-LABEL: @independent:
// CHECK:       no deadlock in any order of the iterations of 1 parallel loop(s) (proven, Chan.d80_free_chunkedV, Chan.valid_expand; D80)
// Iteration 1's get needs iteration 0's put: run alone first, it waits for ever.
// CHECK-LABEL: @get_needs_other:
// CHECK:       DEADLOCK under D80 (proven, Chan.d80_deadlock_chunkedV, Chan.valid_expand): {{.*}}: [1] then [0]
// CHECK-LABEL: @async_ends:
// CHECK:       no deadlock in any order of the iterations of 1 parallel loop(s) (proven, Chan.d80_free_chunkedV, Chan.valid_expand; D80)
// Two loops, each waiting on the other's second iteration.
// CHECK-LABEL: @two_loops: {{.*}} 0 race(s)
// CHECK:       DEADLOCK under D80 (proven, Chan.d80_deadlock_chunkedV, Chan.valid_expand): {{.*}}[0] then [1]; {{.*}}[0] then [1]
