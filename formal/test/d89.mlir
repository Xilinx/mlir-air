// Decision D89: an air.channel.issue marked air.host_chain gives its length to every transfer of
// the ops tagged air.host_chain with its id in its launch instance, each waiting for it; its
// count, when given, is the number of those transfers.

// RUN: air-veir outcome --allow-unregistered-dialect --args=2,3 %S/Inputs/d89_host_chain.mlir 2>/dev/null | filecheck %s --check-prefix=LEN2
// RUN: air-veir outcome --allow-unregistered-dialect --args=4,1 %S/Inputs/d89_host_chain.mlir 2>/dev/null | filecheck %s --check-prefix=LEN4
// RUN: not air-veir outcome --allow-unregistered-dialect --args=2,3 %S/Inputs/d89_bad_count.mlir 2>&1 | filecheck %s --check-prefix=COUNT
// RUN: not air-veir outcome --allow-unregistered-dialect --args=2,3 %S/Inputs/d89_mixed.mlir 2>&1 | filecheck %s --check-prefix=MIXED
// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d89_const_count.mlir 2>&1 | filecheck %s --check-prefix=TEMPLATE

// Two rows, three times: the first 16 elements of %arg1 come from %arg0, the rest keep their own.
// LEN2: @chain: %arg0 = [0..31], %arg1 = [0..15, 1016..1031]
// LEN4: @chain: %arg0 = [0..31], %arg1 = [0..31]
// COUNT: issue_id 0: the host chain's count is 1, its ops run 3 time(s) (D89)
// MIXED: issue_id 0: a host chain's issue and air.device_issue mixed (D89)
// A count of 3 for a loop of a trip count not known: the loop template refuses the host chain.
// TEMPLATE: no loop template either: issue_id 0: a host chain in a loop template
// TEMPLATE-NOT: for every trip count
