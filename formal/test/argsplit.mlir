// Branches on scalar arguments not given (ArgSplit): each argument that only comparisons with
// constants read is split into classes of values, one value checked for each; together they cover
// every value. The cases are in Inputs/argsplit.air.mlir.src.
//
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/argsplit.mlir 2>/dev/null | filecheck %s
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/argsplit.mlir 2>&1 >/dev/null | filecheck %s --check-prefix=ERR
//
// CHECK: @switch_both_sides: branches read the scalar argument(s) %arg0, not given: 5 class(es) of values
// CHECK-SAME: the constants {{\[\[}}0, 1, 2]]
// CHECK: @switch_both_sides [%arg0 = 0]:
// CHECK-NEXT: no deadlock
// CHECK: @switch_both_sides [%arg0 = -1]:
// CHECK-NEXT: no deadlock
// CHECK: @switch_both_sides: every class is clean: for every value of %arg0
// CHECK: @flag: branches read the scalar argument(s) %arg0, not given: 2 class(es)
// CHECK: @flag [%arg0 = -1]:
// CHECK-NEXT: no deadlock
// CHECK: @flag [%arg0 = 0]:
// CHECK-NEXT: no deadlock
// CHECK: @flag: every class is clean: for every value of %arg0
// CHECK: @one_side_guarded: branches read the scalar argument(s) %arg0, not given: 3 class(es)
// CHECK: @one_side_guarded [%arg0 = 4]:
// CHECK-NEXT: DEADLOCK
// CHECK: @one_side_guarded [%arg0 = 3]:
// CHECK-NEXT: no deadlock
// CHECK: @one_side_guarded: 2 of 3 case(s) not clean (above): not for every value of %arg0
//
// An offset from an argument not given is any value: the transfer touches its whole buffer (D23).
// CHECK: @offset_arg: 4 event(s), 2 buffer(s), 0 race(s)
// CHECK-NEXT: note: transfer offsets from scalar arguments not given (--args) stand for every value
// CHECK-NEXT: no deadlock
// CHECK: @offset_arg_overlap: 5 event(s), 2 buffer(s), 1 race(s)
// CHECK-NEXT: note: transfer offsets from scalar arguments not given
// CHECK-NEXT: no deadlock
// CHECK-NEXT: race: WAW on host alloc element 0
//
// A size from an argument not given is tried with sample values (sizes are positive). Past 1, the
// sync put sends more than the get takes: the rest is left in the channel, an error (D75, D81).
// CHECK: @size_arg: transfer sizes depend on the scalar argument(s) %arg0, not given: each is tried with [1, 2, 3]
// CHECK: @size_arg [%arg0 = 1]:
// CHECK-NEXT: no deadlock
// CHECK: @size_arg [%arg0 = 3]:
// CHECK-NEXT: no deadlock
// CHECK-NEXT: error: 16 element(s) of synchronous puts are never got: data left in the channel (D75, D81)
// CHECK: @size_arg: 2 of 3 case(s) not clean (above): not for every value of %arg0
// ERR: error: @also_offset: 'scf.if': the branch condition is not known before running
// ERR-SAME: scalar arguments not split (ArgSplit): %arg0: 'air.channel.put' reads it
//
// A value given is not split; `?` leaves one unknown. With %k = 16 the get misses %m[0]: no race.
// RUN: not air-veir races --allow-unregistered-dialect --args=16 %S/Inputs/argsplit.mlir 2>/dev/null | filecheck %s --check-prefix=GIVEN
// GIVEN: @switch_both_sides: 8 event(s)
// GIVEN: @one_side_guarded: 7 event(s)
// GIVEN-NEXT: DEADLOCK
// GIVEN: @offset_arg_overlap: 5 event(s), 2 buffer(s), 0 race(s)
// RUN: not air-veir races --allow-unregistered-dialect --args=? %S/Inputs/argsplit.mlir 2>/dev/null | filecheck %s --check-prefix=UNKNOWN
// UNKNOWN: @switch_both_sides: branches read the scalar argument(s) %arg0
