// Layer 4: memory ordered by a transfer itself (SEMANTICS.md D36). A put and the get it feeds need
// no token between them (D30: one would deadlock them); a location may be read and
// written within the transfer as long as it is read no later in the stream than it is written.
// D36 is not assumed: it follows from the element semantics (Veir.Air.ChanSem, ChanMem).

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/layer4_transfers.mlir | filecheck %s --check-prefix=RACES
// RUN: air-veir run --allow-unregistered-dialect %S/Inputs/layer4_transfers.mlir | filecheck %s --check-prefix=INTERP

// RACES-LABEL: @same_place: 2 event(s), 1 buffer(s), 0 race(s)
// RACES-NEXT:  no deadlock
// RACES-LABEL: @shift_down: 2 event(s), 1 buffer(s), 0 race(s)
// RACES-NEXT:  no deadlock
// RACES-LABEL: @shift_up: 2 event(s), 1 buffer(s), 1 race(s)
// RACES-NEXT:  no deadlock
// RACES-NEXT:  race: WAR on %arg0 element 1 between the read of element 1 of @C[] and the transfer of element 0 of @C[]
// D36(b) is withdrawn (D82): the get completing does not order the write after the put.
// RACES-LABEL: @reuse_after_get: 3 event(s), 3 buffer(s), 1 race(s)
// RACES-NEXT:  no deadlock
// RACES-NEXT:  race: WAR on %arg0 element 0 between event 0 (air.channel.put) and event 2 (air.dma_memcpy_nd): ordered only through a channel, with no token path between them (D82
// RACES-LABEL: @reuse_unordered: 3 event(s), 3 buffer(s), 1 race(s)
// RACES:       race: WAR on %arg0 element {{[0-9]+}} between the read of element {{[0-9]+}} of @C[] and the transfer of element {{[0-9]+}} of event 2 (air.dma_memcpy_nd)

// INTERP-LABEL: @same_place: %arg0 = [0 : i32, 1 : i32, 2 : i32, 3 : i32]
// INTERP-NEXT:  race-free: every execution ends with this memory
// INTERP-LABEL: @shift_down: %arg0 = [1 : i32, 2 : i32, 2 : i32, 3 : i32]
// INTERP-NEXT:  race-free: every execution ends with this memory
// INTERP-LABEL: @reuse_after_get:
// INTERP-NEXT:  every execution ends with this memory (blocks_outcome, on chunks), but 1 pair(s) of events are ordered only through a channel: races under D82
// INTERP-LABEL: @reuse_unordered:
// INTERP-NEXT:  races (see `races`); an execution with {{.*}} ends differently
