// RUN: air-opt -canonicalize %s | FileCheck %s

// A herd that has finished its channel transfers has also finished the
// accesses of their other ends. The herd's unused arguments for those
// buffers are removed, so the herd touches them only through the transfers.

// The put reads %buf and the herd's get takes what it sends: the dealloc of
// %buf still waits for the herd.
// CHECK-LABEL: func.func @dealloc_after_put_through_herd
// CHECK: %{{.*}}, %[[BUF:.*]] = air.execute -> (memref<64xi32, 1 : i32>)
// CHECK: air.channel.put async {{.*}} @c[] (%[[BUF]]
// CHECK: %[[H:.*]] = air.herd @h async
// CHECK: air.execute [%[[H]]] {
// CHECK-NEXT: memref.dealloc %[[BUF]]

// The herd's put feeds the get that writes %buf: the dealloc of %buf still
// waits for the herd.
// CHECK-LABEL: func.func @dealloc_after_get_through_herd
// CHECK: %{{.*}}, %[[BUF:.*]] = air.execute -> (memref<64xi32, 1 : i32>)
// CHECK: air.channel.get async {{.*}} @d[] (%[[BUF]]
// CHECK: %[[H:.*]] = air.herd @h async
// CHECK: air.execute [%[[H]]] {
// CHECK-NEXT: memref.dealloc %[[BUF]]

// The herd's transfer reads %other, not %buf: the dealloc of %buf waits only
// for its alloc.
// CHECK-LABEL: func.func @unrelated_channel_dropped
// CHECK: %[[T0:.*]], %[[BUF:.*]] = air.execute -> (memref<64xi32, 1 : i32>)
// CHECK: air.herd @h async
// CHECK: air.execute [%[[T0]]] {
// CHECK-NEXT: memref.dealloc %[[BUF]]

// The herd takes what the put sends: its own get is the put's other end, so
// the put finishes only once the herd runs, and the herd must not wait for
// it.
// CHECK-LABEL: func.func @herd_takes_its_own_put
// CHECK: air.herd @h async [%{{[a-z0-9_]+}}] tile

// The get that takes what the put sends waits for the branch that yields the
// copy's token: the copy must not wait for the put.
// CHECK-LABEL: func.func @put_awaited_through_if
// CHECK: scf.if
// CHECK-NEXT: air.execute {
// CHECK-NEXT: memref.copy

air.channel @c [1, 1]
air.channel @d [1, 1]
air.channel @e [1, 1]
air.channel @f [1, 1]
air.channel @g [1, 1]
func.func @dealloc_after_put_through_herd(%out: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%o=%out) : memref<64xi32> {
    %ts = air.segment @seg async args(%so=%o) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %p = air.channel.put async [%t0] @c[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
      %h = air.herd @h async [%t0] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hb=%buf, %ho=%so) : memref<64xi32, 1 : i32>, memref<64xi32> {
        %ta, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
          %m = memref.alloc() : memref<64xi32, 2 : i32>
          air.execute_terminator %m : memref<64xi32, 2 : i32>
        }
        %g = air.channel.get async [%ta] @c[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
        %tc = air.execute [%g] {
          memref.copy %l1, %ho : memref<64xi32, 2 : i32> to memref<64xi32>
        }
        %td = air.execute [%tc] {
          memref.dealloc %l1 : memref<64xi32, 2 : i32>
        }
      }
      %d = air.execute [%h] {
        memref.dealloc %buf : memref<64xi32, 1 : i32>
      }
    }
  }
  return
}

func.func @dealloc_after_get_through_herd(%in: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%i=%in) : memref<64xi32> {
    %ts = air.segment @seg async args(%si=%i) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %g = air.channel.get async [%t0] @d[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
      %h = air.herd @h async [%t0] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hb=%buf, %hi=%si) : memref<64xi32, 1 : i32>, memref<64xi32> {
        %ta, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
          %m = memref.alloc() : memref<64xi32, 2 : i32>
          air.execute_terminator %m : memref<64xi32, 2 : i32>
        }
        %tc = air.execute [%ta] {
          memref.copy %hi, %l1 : memref<64xi32> to memref<64xi32, 2 : i32>
        }
        %p = air.channel.put async [%tc] @d[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
        %td = air.execute [%p] {
          memref.dealloc %l1 : memref<64xi32, 2 : i32>
        }
      }
      %d = air.execute [%h] {
        memref.dealloc %buf : memref<64xi32, 1 : i32>
      }
    }
  }
  return
}

func.func @unrelated_channel_dropped(%out: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%o=%out) : memref<64xi32> {
    %ts = air.segment @seg async args(%so=%o) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %t1, %other = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %p = air.channel.put async [%t1] @e[] (%other[] [] []) : (memref<64xi32, 1 : i32>)
      %h = air.herd @h async [%t0, %t1] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hb=%buf, %ho=%so) : memref<64xi32, 1 : i32>, memref<64xi32> {
        %ta, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
          %m = memref.alloc() : memref<64xi32, 2 : i32>
          air.execute_terminator %m : memref<64xi32, 2 : i32>
        }
        %g = air.channel.get async [%ta] @e[%x, %y] (%l1[] [] []) : (memref<64xi32, 2 : i32>)
        %tc = air.execute [%g] {
          memref.copy %l1, %ho : memref<64xi32, 2 : i32> to memref<64xi32>
        }
        %td = air.execute [%tc] {
          memref.dealloc %l1 : memref<64xi32, 2 : i32>
        }
      }
      %d = air.execute [%h, %t0] {
        memref.dealloc %buf : memref<64xi32, 1 : i32>
      }
    }
  }
  return
}

func.func @herd_takes_its_own_put(%in: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%i=%in) : memref<64xi32> {
    %ts = air.segment @seg async args(%si=%i) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %t1, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
        %m = memref.alloc() : memref<64xi32, 2 : i32>
        air.execute_terminator %m : memref<64xi32, 2 : i32>
      }
      %p = air.channel.put async [%t0] @f[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
      %h = air.herd @h async [%t1, %p] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hl=%l1, %hi=%si) : memref<64xi32, 2 : i32>, memref<64xi32> {
        %g = air.channel.get async @f[%x, %y] (%hl[] [] []) : (memref<64xi32, 2 : i32>)
        %tc = air.execute [%g] {
          memref.copy %hl, %hi : memref<64xi32, 2 : i32> to memref<64xi32>
        }
      }
    }
  }
  return
}

func.func @put_awaited_through_if(%dst: memref<64xi32>, %other: memref<64xi32>, %cond: i1) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%d=%dst, %o=%other, %cc=%cond) : memref<64xi32>, memref<64xi32>, i1 {
    %ts = air.segment @seg async args(%sd=%d, %so=%o, %sc=%cc) : memref<64xi32>, memref<64xi32>, i1 {
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %p = air.channel.put async [%t0] @g[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
      %r = scf.if %sc -> (!air.async.token) {
        %e = air.execute [%p] {
          memref.copy %so, %sd : memref<64xi32> to memref<64xi32>
        }
        scf.yield %e : !air.async.token
      } else {
        %w = air.wait_all async
        scf.yield %w : !air.async.token
      }
      %g = air.channel.get async [%r] @g[] (%sd[] [] []) : (memref<64xi32>)
    }
  }
  return
}

// The put reading %buf waits for the get that writes it, the other end of the
// herd's put. The get orders the herd's transfer before the put, so the herd
// is not kept as a dependency of its own (keeping it, a later pass leaves the
// herd's L1 buffer outside the herd).
// CHECK-LABEL: func.func @other_end_already_awaited
// CHECK: %[[G:.*]] = air.channel.get async [%{{[a-z0-9_]+}}] @k[]
// CHECK: air.channel.put async [%[[G]]] @l[]

air.channel @k [1, 1]
air.channel @l [1, 1]
func.func @other_end_already_awaited(%out: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%o=%out) : memref<64xi32> {
    %ts = air.segment @seg async args(%so=%o) : memref<64xi32> {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %t1, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
        %m = memref.alloc() : memref<64xi32, 2 : i32>
        air.execute_terminator %m : memref<64xi32, 2 : i32>
      }
      %h = air.herd @h async [%t1] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hl=%l1) : memref<64xi32, 2 : i32> {
        %p = air.channel.put async @k[%x, %y] (%hl[] [] []) : (memref<64xi32, 2 : i32>)
      }
      %g = air.channel.get async [%t0] @k[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
      %q = air.channel.put async [%g, %h] @l[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
    }
  }
  return
}

// As above, with the get in a loop that yields its token: the loop's result
// waits for the get, so the herd is dropped as well.
// CHECK-LABEL: func.func @other_end_awaited_through_loop
// CHECK: %[[F:.*]] = scf.for
// CHECK: air.channel.put async [%[[F]]] @n[]

// The get sits in a branch that yields another token: waiting for the
// branch's result does not wait for the get, so the herd is kept.
// CHECK-LABEL: func.func @other_end_in_branch_not_yielded
// CHECK: %[[H:.*]] = air.herd @h
// CHECK: air.channel.put async [{{.*}}%[[H]]{{.*}}] @p[]

air.channel @m [1, 1]
air.channel @n [1, 1]
func.func @other_end_awaited_through_loop(%out: memref<64xi32>) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%o=%out) : memref<64xi32> {
    %ts = air.segment @seg async args(%so=%o) : memref<64xi32> {
      %c0_s = arith.constant 0 : index
      %c1_s = arith.constant 1 : index
      %c2_s = arith.constant 2 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %t1, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
        %m = memref.alloc() : memref<64xi32, 2 : i32>
        air.execute_terminator %m : memref<64xi32, 2 : i32>
      }
      %h = air.herd @h async [%t1] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hl=%l1) : memref<64xi32, 2 : i32> {
        %p = air.channel.put async @m[%x, %y] (%hl[] [] []) : (memref<64xi32, 2 : i32>)
      }
      %f = scf.for %i = %c0_s to %c2_s step %c1_s iter_args(%it = %t0) -> (!air.async.token) {
        %g = air.channel.get async [%it] @m[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
        scf.yield %g : !air.async.token
      }
      %q = air.channel.put async [%f, %h] @n[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
    }
  }
  return
}

air.channel @o [1, 1]
air.channel @p [1, 1]
func.func @other_end_in_branch_not_yielded(%out: memref<64xi32>, %cond: i1) {
  %c1 = arith.constant 1 : index
  %tl = air.launch async (%lx, %ly) in (%lsx=%c1, %lsy=%c1) args(%o=%out, %co=%cond) : memref<64xi32>, i1 {
    %ts = air.segment @seg async args(%so=%o, %cs=%co) : memref<64xi32>, i1 {
      %c1_s = arith.constant 1 : index
      %t0, %buf = air.execute -> (memref<64xi32, 1 : i32>) {
        %m = memref.alloc() : memref<64xi32, 1 : i32>
        air.execute_terminator %m : memref<64xi32, 1 : i32>
      }
      %t1, %l1 = air.execute -> (memref<64xi32, 2 : i32>) {
        %m = memref.alloc() : memref<64xi32, 2 : i32>
        air.execute_terminator %m : memref<64xi32, 2 : i32>
      }
      %h = air.herd @h async [%t1] tile (%x, %y) in (%sx=%c1_s, %sy=%c1_s) args(%hl=%l1) : memref<64xi32, 2 : i32> {
        %p = air.channel.put async @o[%x, %y] (%hl[] [] []) : (memref<64xi32, 2 : i32>)
      }
      %b = scf.if %cs -> (!air.async.token) {
        %g = air.channel.get async [%t0] @o[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
        %w = air.wait_all async [%t0]
        scf.yield %w : !air.async.token
      } else {
        scf.yield %t0 : !air.async.token
      }
      %q = air.channel.put async [%b, %h] @p[] (%buf[] [] []) : (memref<64xi32, 1 : i32>)
    }
  }
  return
}
