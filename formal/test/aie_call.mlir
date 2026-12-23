// T16: a core's call to a func with a body in the device runs that body in place; a cast of a
// buffer names that buffer. The inputs are air-to-aie outputs of mlir-air PR #2510, which outlines
// the lock-free compute cores repeat into shared funcs: two cores each store 7 into their own
// buffer through one shared func, and the ring-stream relay of
// air_channel_release_ring_stream.mlir with its compute shared.
//
// RUN: air-veir aie --allow-unregistered-dialect --all-outcomes %S/Inputs/aie_call_shared.mlir 2>/dev/null | filecheck %s --check-prefix=SHARED
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_call_ring_stream.mlir 2>/dev/null | filecheck %s --check-prefix=RING
//
// SHARED: proven (AieCert.Cert.exact)
// SHARED: 1 distinct final content(s) of all buffers
// SHARED-NEXT: buf1 = [7 x 16], buf0 = [7 x 16]
// RING: proven (AieCert.Cert.exact)
// RING: no deadlock
// RING: no race: no reachable state has two agents' next steps touching one buffer, one writing
