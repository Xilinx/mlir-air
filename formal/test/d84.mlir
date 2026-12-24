// Decision D84: a func.call reads and writes only the elements of the memrefs it is passed (its
// callee reaches memory only through them), not their whole buffers (D22).

// RUN: air-veir races --allow-unregistered-dialect %S/Inputs/d84_call_view.mlir 2>/dev/null | filecheck %s

// CHECK: @f: 15 event(s), 2 buffer(s), 0 race(s)
// CHECK: no deadlock (proven, Chan.checkH_true)
