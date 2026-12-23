// The AIE model (formal/docs/AIE_SEMANTICS.md): an aie.device after air-to-aie and airrt-to-npu,
// explored over every interleaving of locks, DMA transfers, cores and the runtime sequence.
// Verdicts come with a certificate checked by Veir.Air.AieCert: every listed state is reachable,
// and, when the list is closed under the model's steps, it is every reachable state.

// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_passthrough.mlir 2>/dev/null | filecheck %s --check-prefix=PASS
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_passthrough_deadlock.mlir 2>/dev/null | filecheck %s --check-prefix=DEAD
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_passthrough_race.mlir 2>/dev/null | filecheck %s --check-prefix=RACE

// PASS: @seg: 4 DMA channel(s), 1 core(s), 4 lock(s), 2 task(s)
// PASS-NEXT: proven (AieCert.Cert.exact): these are exactly the reachable states
// PASS-NEXT: no deadlock
// PASS-NEXT: 1 distinct outcome(s) of host memory
// PASS-NEXT: %arg0 = [0..63], %arg1 = [0..63]
// PASS-NEXT: 1 distinct final content(s) of all buffers
// PASS-NEXT: no race

// DEAD: DEADLOCK: the runtime sequence cannot finish
// DEAD: 0 distinct outcome(s)

// RACE: no deadlock
// RACE-NEXT: 2 distinct outcome(s) of host memory
// RACE: %arg1 = [undef x 64]
// RACE: RACE: in a reachable state (AieCert.Cert.parents_sound), 'tile (0, 2) MM2S 0 -> shim (0, 0) S2MM 0: 64 element(s)' and 'shim (0, 0) MM2S 0 -> tile (0, 2) S2MM 0: 64 element(s)' can each happen next and both touch buf0, one writing

// Runtime-sequence arguments as bare pointers (memref<*xi32>, D63): each reaches one past the last
// position a BD moves.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_passthrough_bare.mlir 2>/dev/null | filecheck %s --check-prefix=BARE
// BARE: no deadlock
// BARE-NEXT: 1 distinct outcome(s) of host memory
// BARE-NEXT: %arg0 = [0..63], %arg1 = [0..63]

// A BD moving an element past the end of its buffer is refused.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_oob.mlir 2>/dev/null | filecheck %s --check-prefix=OOB
// OOB: refused: aie.dma_bd: element 64 moves position 64, outside its buffer of 64 elements

// T17: a task's BD with four dimensions iterates: run k of the task (repeat_count) moves the inner
// three, shifted by k times the outermost stride. Inputs/aie_bd_iteration.aie.mlir.src, with the
// output BD iterating ([2, 1, 1, 32], strides [32, 0, 0, 1]) or not ([1, 1, 1, 32]).
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_iteration.mlir 2>/dev/null | filecheck %s --check-prefix=ITER
// ITER: no deadlock
// ITER-NEXT: 1 distinct outcome(s) of host memory
// ITER-NEXT: %arg0 = [0..63], %arg1 = [0..63]
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_iteration_one_side.mlir 2>/dev/null | filecheck %s --check-prefix=ITER1
// ITER1: 1 distinct outcome(s) of host memory
// ITER1-NEXT: %arg0 = [0..63], %arg1 = [32..63, 1032..1063]

// T17 through an `iteration` attribute, starting at step 1: the input's runs read its second half,
// then its first. Inputs/aie_bd_iteration_attr.aie.mlir.src.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_iteration_attr.mlir 2>/dev/null | filecheck %s --check-prefix=ITERATTR
// ITERATTR: 1 distinct outcome(s) of host memory
// ITERATTR-NEXT: %arg0 = [0..63], %arg1 = [32..63, 0..31]

// An iteration on a BD of a static chain (aie.mem) is refused, not ignored.
// Inputs/aie_bd_iteration_static.aie.mlir.src.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_iteration_static.mlir 2>/dev/null | filecheck %s --check-prefix=ITERSTATIC
// ITERSTATIC: refused: aie.dma_bd: an iteration on a BD outside a runtime-sequence task is not supported

// T18: a memtile MM2S BD pads its pattern with zeros. Inputs/aie_bd_padding.aie.mlir.src.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_padding.mlir 2>/dev/null | filecheck %s --check-prefix=PAD
// PAD: no deadlock
// PAD-NEXT: 1 distinct outcome(s) of host memory
// PAD-NEXT: %arg0 = [0..31], %arg1 = [0..31, 0 x 32]

// T18 refusals: a nonzero pad_value, and padding on a receiving BD (the PAD input, changed).
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_pad_value.mlir 2>/dev/null | filecheck %s --check-prefix=PADVAL
// PADVAL: refused: aie.dma_start: a nonzero pad_value is not supported
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_bd_pad_receive.mlir 2>/dev/null | filecheck %s --check-prefix=PADRECV
// PADRECV: refused: tile (0, 1) S2MM 0: padding on a receiving BD is not supported

// Through an L2 memtile: correct.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_l2.mlir 2>/dev/null | filecheck %s --check-prefix=L2
// L2: no deadlock
// L2-NEXT: 1 distinct outcome(s) of host memory
// L2-NEXT: %arg0 = [0..63], %arg1 = [0..63]

// An in-place relay in a loop. The AIR input is deterministic; the lowered design is not.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_inplace_relay.mlir 2>/dev/null | filecheck %s --check-prefix=RELAY
// The explored states are closed under the model's steps, so these are all its outcomes.
// RELAY: proven (AieCert.Cert.exact)
// RELAY: no deadlock
// RELAY-NEXT: 4 distinct outcome(s) of host memory
// RELAY-DAG: %arg1 = [0..63]
// RELAY-DAG: %arg1 = [32..63, 32..63]

// Without the fallback to partial-order reduction: the same verdicts.
// RUN: air-veir aie --no-por --allow-unregistered-dialect %S/Inputs/aie_l2.mlir 2>/dev/null | filecheck %s --check-prefix=L2
// RUN: not air-veir aie --no-por --allow-unregistered-dialect %S/Inputs/aie_inplace_relay.mlir 2>/dev/null | filecheck %s --check-prefix=RELAY
// RUN: not air-veir aie --no-por --allow-unregistered-dialect %S/Inputs/aie_passthrough_deadlock.mlir 2>/dev/null | filecheck %s --check-prefix=DEAD

// A relay through a copy into a second buffer (AIR's passthrough_channel pattern): the core's
// load/store loops are interpreted, and the design is correct, unlike the in-place relay.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_copy_relay.mlir 2>/dev/null | filecheck %s --check-prefix=COPY
// COPY: no deadlock
// COPY-NEXT: 1 distinct outcome(s) of host memory
// COPY-NEXT: %arg0 = [0..31], %arg1 = [0..31]
// The AIR program has the same outcome (memref.copy is interpreted element by element).
// RUN: air-veir outcome --allow-unregistered-dialect %S/Inputs/copy_relay_input.mlir 2>/dev/null | filecheck %s --check-prefix=COPYAIR
// COPYAIR: @f: %arg0 = [0..31], %arg1 = [0..31]

// Packet flows (T6-T10): two tiles return their halves through packet flows.
// RUN: air-veir aie --allow-unregistered-dialect %S/Inputs/aie_packet.mlir 2>/dev/null | filecheck %s --check-prefix=PKT
// PKT: no deadlock
// PKT-NEXT: 1 distinct outcome(s) of host memory
// PKT-NEXT: %arg0 = [0..31], %arg1 = [0..31]

// Both packet flows into one S2MM: the packets arrive whole (T8), in either order; never mixed.
// RUN: not air-veir aie --all-outcomes --allow-unregistered-dialect %S/Inputs/aie_packet_fanin.mlir 2>/dev/null | filecheck %s --check-prefix=FANIN
// RUN: not air-veir aie --no-por --all-outcomes --allow-unregistered-dialect %S/Inputs/aie_packet_fanin.mlir 2>/dev/null | filecheck %s --check-prefix=FANIN
// FANIN: no deadlock
// FANIN-NEXT: 2 distinct outcome(s) of host memory
// FANIN-DAG: %arg1 = [0..31]
// FANIN-DAG: %arg1 = [16..31, 0..15]

// T14: a BD's acquire with acq_en = false is disabled. Without the acquire, the passthrough's
// MM2S may send the buffer before the S2MM has filled it.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_passthrough_acq_en.mlir 2>/dev/null | filecheck %s --check-prefix=ACQEN
// ACQEN: proven (AieCert.Cert.exact)
// ACQEN: no deadlock
// ACQEN-NEXT: 2 distinct outcome(s) of host memory
// ACQEN-DAG: %arg1 = [undef x 64]
// ACQEN-DAG: %arg1 = [0..63]
// ACQEN: 'tile (0, 2) MM2S 0 -> shim (0, 0) S2MM 0: 64 element(s)' and 'shim (0, 0) MM2S 0 -> tile (0, 2) S2MM 0: 64 element(s)' can each happen next
// On a core it is refused.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_core_acq_en.mlir 2>&1 | filecheck %s --check-prefix=ACQEN-CORE
// ACQEN-CORE: @seg: refused: core: 'aie.use_lock' with acq_en = false (T14: only in a BD)
// shared_l1_single_herd: the memtile's S2MM releases its four consumers' locks in BDs whose acquire
// is disabled. Read as enabled acquires, every run deadlocks.
// Explored with partial-order reduction only: the verdicts hold for the states explored, and the
// run is not clean.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_shared_l1_acq_en.mlir 2>/dev/null | filecheck %s --check-prefix=ACQEN-SL1
// ACQEN-SL1: @seg: 14 DMA channel(s), 4 core(s), 26 lock(s), 2 task(s)
// ACQEN-SL1-NEXT: completeness rests on partial-order reduction, which is not proven
// ACQEN-SL1-NEXT: no deadlock in the states explored
// ACQEN-SL1-NEXT: 1 distinct outcome(s) of host memory in the states explored
// ACQEN-SL1: no race in the states explored

// A shim task's dma_bd carries its packet (T6). Two shim channels send packets to one in-order
// S2MM ring, which takes them in either order (T8, T9): 3 outcomes, not 1.
// RUN: not air-veir aie --allow-unregistered-dialect %S/Inputs/aie_packet_task_bd.mlir 2>/dev/null | filecheck %s --check-prefix=PKTBD
// PKTBD: @seg: 5 DMA channel(s), 1 core(s), 8 lock(s), 4 task(s)
// PKTBD-NEXT: proven (AieCert.Cert.exact)
// PKTBD-NEXT: no deadlock
// PKTBD-NEXT: 3 distinct outcome(s) of host memory

// What an iteration argument of a core's scf.for may point to is found by compiling the body
// until it stops growing. Rotating 8 addresses settles within the 8 compilations allowed; 9 does
// not, and the core is refused rather than compiled with what it may point to still incomplete.
// RUN: air-veir aie %S/Inputs/aie_core_rotate_8.mlir 2>/dev/null | filecheck %s --check-prefix=ROT8
// ROT8: no deadlock
// ROT8: no race
// RUN: not air-veir aie %S/Inputs/aie_core_rotate_9.mlir 2>&1 | filecheck %s --check-prefix=ROT9
// ROT9: refused: core: the buffers an scf.for's iteration arguments point to did not stabilize within 8 compilations of its body
