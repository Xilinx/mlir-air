// Decision D87: air.refeed_count = N on an L2 get is N receives of its pattern into the same
// place, in order, as the loop air-opt-memtile-dma-bds folded (the memtile's descriptor repeats
// for them). The channel's count does not apply to a get. A count on a get outside L2 is refused:
// the lowering does not count it.

// RUN: air-veir outcome %S/Inputs/d87_get_rounds.mlir 2>/dev/null | filecheck %s
// RUN: not air-veir races %S/Inputs/d87_get_rounds.mlir 2>/dev/null | filecheck %s --check-prefix=RACES
// RUN: not air-veir races %S/Inputs/d87_get_l1.mlir 2>&1 | filecheck %s --check-prefix=L1

// The get takes all three rounds and the host reads what the core wrote (linalg.fill is an
// uninterpreted op, D22); without the count, two rounds are left in the channel.
// CHECK: @l2_rounds: %arg0 = [opaque<{{[0-9]+}}:{{[0-9]+}}>

// RACES-LABEL: @l2_rounds:
// RACES-NOT: error
// RACES: no deadlock (proven, Chan.checkH_true)
// RACES-LABEL: @l2_no_count:
// RACES: error: 8 element(s) of synchronous puts are never got

// L1: air.refeed_count on a get into a buffer outside L2 (D87: only an L2 get counts the rounds it receives)
