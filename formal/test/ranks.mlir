// Symmetric memory (one buffer per rank, created as a family), cross-rank DMAs (src_rank /
// dst_rank address that rank's buffer), air.translate and air.custom (SEMANTICS.md D49).

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/ranks.mlir 2>/dev/null | filecheck %s --check-prefix=RACES
// RUN: air-veir run --allow-unregistered-dialect %S/Inputs/ranks.mlir 2>/dev/null | filecheck %s --check-prefix=INTERP
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/refuse_symmetric_outside_rank.mlir 2>&1 | filecheck %s --check-prefix=OUTSIDE
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/refuse_translate_wrong_from.mlir 2>&1 | filecheck %s --check-prefix=FROM
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/refuse_src_rank_out_of_range.mlir 2>&1 | filecheck %s --check-prefix=RANGE

// D82: rank 0's write and rank 1's read are ordered only through the signal channel, and no
// token can join two ranks: a race. Data between instances travels in the channel itself.
// RACES-LABEL: @signalled_read: 6 event(s), 6 buffer(s), 1 race(s)
// RACES-NEXT:  no deadlock
// RACES-NEXT:  race: RAW on host alloc (iteration [0]) (symmetric, rank 0) element 0 between event 1 (iteration [0]) (air.dma_memcpy_nd (blocking)) and event 4 (iteration [1]) (air.dma_memcpy_nd (blocking)): ordered only through a channel
// RACES-LABEL: @unsignalled_read: 4 event(s), 4 buffer(s), 1 race(s)
// RACES:       race: RAW on host alloc (iteration [0]) (symmetric, rank 0) element {{[0-9]+}} between the transfer of element {{[0-9]+}} of event 1 (iteration [0]) (air.dma_memcpy_nd) and the read of element {{[0-9]+}} of event 2 (iteration [1]) (air.dma_memcpy_nd)
// RACES-LABEL: @translate_read: 6 event(s), 7 buffer(s), 1 race(s)
// RACES:       ordered only through a channel
// RACES-LABEL: @signalled_read_tokens: 6 event(s), 6 buffer(s), 1 race(s)
// RACES:       ordered only through a channel
// RACES-LABEL: @custom_ordered: 2 event(s), 2 buffer(s), 0 race(s)
// RACES-LABEL: @custom_unordered: 2 event(s), 2 buffer(s), 1 race(s)

// One outcome, but the order comes only from the channel (D82).
// INTERP-LABEL: @signalled_read: %arg0 = [1000 : i32, 1001 : i32, 1002 : i32, 1003 : i32]
// INTERP-NEXT:  every execution ends with this memory (blocks_outcome, on chunks), but 1 pair(s) of events are ordered only through a channel: races under D82
// INTERP-LABEL: @unsignalled_read:
// INTERP-NEXT:  races (see `races`); an execution with {{.*}} ends differently
// INTERP-LABEL: @translate_read: %arg0 = [1000 : i32, 1001 : i32, 1002 : i32, 1003 : i32]
// INTERP-LABEL: @custom_unordered:
// INTERP-NEXT:  races (see `races`); an execution with {{.*}} ends differently

// OUTSIDE: symmetric memory needs an enclosing air.rank (D49)
// FROM: the source is rank 0's buffer, not rank 1's (undefined, D49)
// RANGE: rank 5 is outside the air.rank's 2 rank(s)
