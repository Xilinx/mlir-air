// Decision D83: a put's channel index lies within the channel's size, a get's within its
// broadcast_shape (its size without one); an index outside names no subchannel and is an error.

// RUN: not air-veir races --allow-unregistered-dialect %S/Inputs/d83_index.mlir 2>&1 | filecheck %s
// RUN: air-veir races --allow-unregistered-dialect %S/Inputs/d83_index_ok.mlir 2>/dev/null | filecheck %s --check-prefix=OK

// CHECK: error: @row_index: air.channel.get (iteration [0, 0, 1]): index 1 in dimension 0 of @B1 is outside its destinations [1, 2] (D83)

// OK: @zero_index: {{.*}} 0 race(s)
// OK-NEXT: no deadlock (proven, Chan.checkH_true)
