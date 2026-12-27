// Decision D76: each instance of an air.segment has its own streams for the channels whose
// endpoints are all inside that segment. A channel whose endpoints are in two segment ops belongs to
// no single segment: it is its launch instance's, and the segments communicate through it.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d76_segment_streams.mlir 2>/dev/null | filecheck %s

// CHECK-LABEL: @two_segments: 14 event(s), 4 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @per_instance: 6 event(s), 2 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @instances_communicate:
// CHECK-NEXT:  error: @C[0, 0]: event 1's put in air.segment instance [0, 0] feeds a slot only instance [1, 0] gets from (event 2)
// CHECK-NEXT:  DEADLOCK (proven, Chan.checkH_false)
