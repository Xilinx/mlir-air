// Decision D81: an op written without `async` runs line by line. A synchronous put completes when
// its data is handed to the channel; a synchronous get completes when it has all its elements; a
// put from an async op is a rendezvous. The cases are in Inputs/d81_sync_order.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d81_sync_order.mlir 2>/dev/null | filecheck %s
// RUN: air-veir run --allow-unregistered-dialect %S/Inputs/d81_sync_order.mlir 2>/dev/null | filecheck %s --check-prefix=INTERP

// CHECK-LABEL: @put_then_get: 2 event(s), 2 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @get_then_put: 2 event(s), 2 buffer(s), 0 race(s)
// CHECK-NEXT:  DEADLOCK (proven, Chan.checkH_false): no execution completes; these events never finish: event 0 (air.channel.get (sync)), event 1 (air.channel.put (sync))
// CHECK-LABEL: @fifo_order: 4 event(s), 4 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @ends_ordered_through_copy: 3 event(s), 2 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @launch_to_herd: 9 event(s), 3 buffer(s), 0 race(s)
// CHECK-NEXT:  no deadlock (proven, Chan.checkH_true)
// CHECK-LABEL: @tiles_race: 4 event(s), 2 buffer(s), 1 race(s)
// CHECK:       race: WAW on %arg1
// CHECK-LABEL: @async_then_sync: 2 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAR on %arg0

// The first put's elements reach the first get (D33, D34).
// INTERP-LABEL: @fifo_order: %arg0 = [0 : i32, 1 : i32, 2 : i32, 3 : i32], %arg1 = [1000 : i32, 1001 : i32, 1002 : i32, 1003 : i32], %arg2 = [0 : i32, 1 : i32, 2 : i32, 3 : i32], %arg3 = [1000 : i32, 1001 : i32, 1002 : i32, 1003 : i32]
// INTERP-NEXT:  race-free
// The get receives %a as it was when the put handed it over, not the copy's values.
// INTERP-LABEL: @ends_ordered_through_copy: %arg0 = [0 : i32, 1 : i32, 2 : i32, 3 : i32], %arg1 = [1000 : i32, 1001 : i32, 1002 : i32, 1003 : i32]
// INTERP-NEXT:  race-free
// INTERP-LABEL: @launch_to_herd: %arg0 = [0 : i32, 1 : i32, 2 : i32, 3 : i32], %arg1 = [0 : i32, 1 : i32, 2 : i32, 3 : i32], %arg2 = [0 : i32, 1 : i32, 2 : i32, 3 : i32]
// INTERP-NEXT:  race-free
