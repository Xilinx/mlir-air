// RUN: air-opt -canonicalize %s | FileCheck %s

// Canonicalization drops a dependency whose op does not conflict with the
// sink, but not the order to earlier ops that do: those are reached through
// the dropped dependency.

// C overwrites %a after B, which waits for the read A of %a.
// CHECK-LABEL: func.func @write_after_unrelated
// CHECK: %[[A:.*]] = air.execute {
// CHECK-NEXT: memref.copy %arg0, %arg1
// CHECK: %[[B:.*]] = air.execute [%[[A]]] {
// CHECK: air.execute [%[[B]]] {
// CHECK-NEXT: memref.copy %arg3, %arg0

// The dealloc of %a stays after its read, two unrelated ops later.
// CHECK-LABEL: func.func @dealloc_two_hops
// CHECK: memref.copy %arg1, %arg2
// CHECK-NEXT: }
// CHECK-NEXT: air.execute [%{{.*}}] {
// CHECK-NEXT: memref.dealloc

// The order to the read of %a goes through a loop that does not touch %a.
// CHECK-LABEL: func.func @through_loop
// CHECK: %[[L:.*]] = scf.for
// CHECK: air.execute [%[[L]]] {
// CHECK-NEXT: memref.copy %arg3, %arg0

// The sink uses a value from an execute it reaches only through B.
// CHECK-LABEL: func.func @uses_result_reached
// CHECK: memref.copy %arg2, %arg1
// CHECK-NEXT: }
// CHECK-NEXT: air.execute [%{{.*}}] {
// CHECK-NEXT: memref.load

// Nothing before B conflicts with C: C's dependency is dropped.
// CHECK-LABEL: func.func @unrelated_path_dropped
// CHECK: memref.copy %arg2, %arg1
// CHECK-NEXT: }
// CHECK-NEXT: air.execute {
// CHECK-NEXT: memref.copy %arg3, %arg0

func.func @write_after_unrelated(%a: memref<16xi32>, %x: memref<16xi32>, %y: memref<16xi32>, %z: memref<16xi32>) {
  %t1 = air.execute {
    memref.copy %a, %x : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute [%t1] {
    memref.copy %z, %y : memref<16xi32> to memref<16xi32>
  }
  %t3 = air.execute [%t2] {
    memref.copy %z, %a : memref<16xi32> to memref<16xi32>
  }
  return
}

func.func @dealloc_two_hops(%x: memref<16xi32>, %y: memref<16xi32>, %z: memref<16xi32>) {
  %ta, %a = air.execute -> (memref<16xi32>) {
    %m = memref.alloc() : memref<16xi32>
    air.execute_terminator %m : memref<16xi32>
  }
  %t1 = air.execute [%ta] {
    memref.copy %a, %x : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute [%t1] {
    memref.copy %z, %y : memref<16xi32> to memref<16xi32>
  }
  %t3 = air.execute [%t2] {
    memref.copy %y, %z : memref<16xi32> to memref<16xi32>
  }
  %t4 = air.execute [%t3] {
    memref.dealloc %a : memref<16xi32>
  }
  return
}

func.func @through_loop(%a: memref<16xi32>, %x: memref<16xi32>, %y: memref<16xi32>, %z: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t1 = air.execute {
    memref.copy %a, %x : memref<16xi32> to memref<16xi32>
  }
  %l = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %t1) -> (!air.async.token) {
    %e = air.execute [%t] {
      memref.copy %z, %y : memref<16xi32> to memref<16xi32>
    }
    scf.yield %e : !air.async.token
  }
  %t3 = air.execute [%l] {
    memref.copy %z, %a : memref<16xi32> to memref<16xi32>
  }
  return
}
func.func @uses_result_reached(%a: memref<16xi32>, %y: memref<16xi32>, %z: memref<16xi32>, %n: index) {
  %te, %i = air.execute -> (index) {
    %c1 = arith.constant 1 : index
    %s = arith.addi %n, %c1 : index
    air.execute_terminator %s : index
  }
  %t2 = air.execute [%te] {
    memref.copy %z, %y : memref<16xi32> to memref<16xi32>
  }
  %t3 = air.execute [%t2] {
    %v = memref.load %a[%i] : memref<16xi32>
    memref.store %v, %a[%i] : memref<16xi32>
  }
  return
}

func.func @unrelated_path_dropped(%a: memref<16xi32>, %x: memref<16xi32>, %y: memref<16xi32>, %z: memref<16xi32>) {
  %t1 = air.execute {
    memref.copy %x, %y : memref<16xi32> to memref<16xi32>
  }
  %t2 = air.execute [%t1] {
    memref.copy %y, %x : memref<16xi32> to memref<16xi32>
  }
  %t3 = air.execute [%t2] {
    memref.copy %z, %a : memref<16xi32> to memref<16xi32>
  }
  return
}
