// Decision D90: a counting token bound to a buffer (air.token.alloc), acquired and released by
// air.token.acquire / air.token.release. A token's acquires are ordered, and so are its releases;
// each acquire waits for the release that covers it, and is ordered after it.

// RUN: air-veir races --allow-unregistered-dialect %S/Inputs/d90_handoff.mlir 2>&1 | filecheck %s --check-prefix=HANDOFF
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d90_no_acquire.mlir 2>&1 | filecheck %s --check-prefix=NOACQ
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d90_no_release.mlir 2>&1 | filecheck %s --check-prefix=NOREL
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d90_zero_init.mlir 2>&1 | filecheck %s --check-prefix=ZERO
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d90_two_readers.mlir 2>&1 | filecheck %s --check-prefix=TWO
// RUN: air-veir races --allow-unregistered-dialect %S/Inputs/d90_two_writers.mlir 2>&1 | filecheck %s --check-prefix=WRITERS
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d90_two_writers_no_acquire.mlir 2>&1 | filecheck %s --check-prefix=WNOACQ
// RUN: air-veir outcome --allow-unregistered-dialect %S/Inputs/d90_branch.mlir 2>&1 | filecheck %s --check-prefix=BRANCH

// HANDOFF: @pc: {{.*}} 0 race(s)
// HANDOFF: no deadlock (proven
// NOACQ: @pc: {{.*}} 2 race(s)
// NOACQ: race: WAR on host alloc
// NOREL: the acquire of event {{[0-9]+}} needs 1 released in all, more than its releases give (D90: the program deadlocks)
// ZERO: wait for each other in a cycle: {{.*}} (D90: the program deadlocks)
// TWO: acquires of events {{[0-9]+}} and {{[0-9]+}} with no token path between them (D90: a token's acquires are ordered)
// WRITERS: @two_w: {{.*}} 0 race(s)
// WRITERS: no deadlock (proven
// WNOACQ: race: WAR on host alloc element 8 between the read of element {{[0-9]+}} of @out[] and finish of event {{[0-9]+}} {{.*}}(func.call @flush)
// BRANCH: @branch: %arg0 = [7 x 16]
