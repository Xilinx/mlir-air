// Decision D85: air.device_issue_count = 0 makes the tagged op as many transfers as the issues of
// its id that run in its launch instance, in order, each started by the next issue (as D58).

// RUN: air-veir outcome --allow-unregistered-dialect %S/Inputs/d85_uncounted.mlir 2>/dev/null | filecheck %s

// CHECK: @uncounted: %arg0 = [0..15], %arg1 = [0..3, 8..11]
