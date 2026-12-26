// Decision D82: tokens are the only order between events, for memory. A channel orders nothing
// beyond its two ends; the two ends of one transfer are ordered by the channel itself (D36a). The
// cases are in Inputs/d82_token_order.air.mlir.src.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d82_token_order.mlir 2>/dev/null | filecheck %s

// CHECK-LABEL: @dealloc_after_herd: 6 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAR on %arg0 element 0 between event 0 (air.channel.put) and event 5 (air.execute): ordered only through a channel, with no token path between them (D82
// CHECK-LABEL: @dealloc_after_herd_and_put: 6 event(s), 3 buffer(s), 0 race(s)
// CHECK-LABEL: @shift_down: 2 event(s), 1 buffer(s), 0 race(s)
// CHECK-LABEL: @overwrite_after_get: 3 event(s), 3 buffer(s), 1 race(s)
// CHECK:       race: WAR on %arg0 element 0 between event 0 (air.channel.put) and event 2 (air.execute): ordered only through a channel
// CHECK-LABEL: @overwrite_after_put: 3 event(s), 3 buffer(s), 0 race(s)
