# AIR semantic decisions

Every choice about what an AIR construct *means* is recorded here, with its status. A theorem is
only as good as the model it is about, and the model is only as good as these decisions. They are
made by the AIR developers, not inferred from the code alone.

Status: ✅ confirmed by an AIR developer · ❓ pending confirmation · ❌ rejected (the old reading
is wrong; the replacement is pending or recorded).

| # | Decision | Status | Where encoded | Theorems that depend on it |
| --- | --- | --- | --- | --- |
| D1 | Blocking `air.wait_all` | ✅ 2026-11-13 | `EventKind.waitAllBlocking`, `Event.implicitDeps` | `steps_between_iff` (applied to the AIR rewrite) |
| D2 | `air.wait_all async` does not block | ✅ 2026-11-13 | `EventKind.waitAll` | — |
| D3 | Unordered async ops may run in any order and overlap | ✅ 2026-11-13 | `Ready`, `Step` | all trace theorems |
| D4 | A value is ordered by a token path, direct or transitive; with no path, the program is wrong | ✅ 2026-11-13 | `Program.finishEvent` (fault), `Program.unorderedReads` | `Program.steps_reduce_iff` |
| D5 | `func.return` does not wait for outstanding events | ✅ 2026-11-13 | `func.return` is not an event | none yet |
| D6 | Conflicting memory accesses (RAW, WAR, WAW) must be ordered by tokens | ✅ 2026-11-13 | not encoded (memory not modelled) | none yet |
| D7 | Effects of an `air.execute` take place at its finish | ❓ awaits the proof described below; no question for the AIR developers | `Sem`, `Program.sem` | `Program.steps_reduce_iff` |
| D8 | Terminator/result mismatch is an AIR verifier bug | ✅ 2026-11-13 | `executeBody` refuses it | — |
| D9 | `!air.token` and affinity/concurrency lists are planned | ✅ 2026-11-13 | not encoded | — |
| D10 | `air-dependency-canonicalize` is an exact transitive reduction | ✅ 2026-11-13 | `DepGraph.reduce` | `reach_reduce_iff`, `steps_reduce_iff` |
| D11 | Function-level `arith.constant` runs before any event | not a semantic choice | `Program.initState` | — |
| D12 | An op's async dependencies are waited for before it starts, DMAs included | ✅ 2026-11-13 | `Ready` | all trace theorems |
| D13 | A DMA is an async op with read and write footprints; correctness is that conflicting accesses are ordered by tokens | ✅ 2026-11-13 (my time-window model ❌) | layer 2, not yet encoded | — |
| D14 | Access-pattern addressing: element `k` at `Σ (offsets[i] + k[i]) · strides[i]`, every dimension's offset counted in its stride, the innermost included | ✅ 2026-11-13; ✅ as the standard 2026-11-20: AIR follows upstream's strided-layout addressing (a pattern = `reinterpret_cast` of the view's start with the pattern's strides, then a unit-step `subview` at the offsets), not the hardware's encoding. AIR's L1/L2 BD lowering (`get1DOffset`, innermost offset in elements) and `ComposeMemrefOp`'s view fold disagree with it | layer 2 | — |
| D14a | Empty offsets with sizes and strides given (`%m[] [16, 8] [8, 1]`) mean every offset 0 | from AIR's own lowering (`get1DOffset`, `AIRToAIESchedulingUtils.cpp`: empty offsets → 0), mlir-air `9848a566f` | `sidePositions` | — |
| D14b | An explicit pattern (sizes and strides given) on a view whose element 0 lies at position 0 of its buffer addresses the buffer as on the buffer itself. At another offset, see D14c | needs no decision: there the view's position and AIR's composition agree (both `Σ (p_i + k_i) · t_i`); checked against `-canonicalize`, 2026-11-17 | `Instance.viewSide`, `Channels.endpoint` | — |
| D14c | An explicit pattern on a view at any position addresses the view's buffer from the position of the view's element 0, in elements of the buffer: `base + Σ (o_i + k_i) · s_i` (D14b is `base` 0; the convention of the hardware's descriptors). An offset not known before running (true dynamism) is any value: the transfer touches its whole buffer (D23). A view whose own positions are not known before running is refused | ✅ 2026-11-20 ("not undefined; true dynamism"; this convention agreed) | `DmaSide.fromBase`, `Instance.viewSide` | footprints; `Chan.*` theorems |
| D15 | DMA src and dst have their own patterns; stride 0 repeats; `N(dst) = N(src) + padding` | ✅ 2026-11-13 | layer 2 | — |
| D16 | Memory spaces 0 = L3, 1 = L2, 2 = L1; disjoint address spaces at function scope | ✅ 2026-11-13 | layer 2 | — |
| D17 | `memref.dealloc` ends a lifetime; deallocating a buffer with an unordered access is an error | ✅ 2026-11-13 | layer 2 | — |
| D19 | Distinct top-level memref arguments are distinct storage | ✅ 2026-11-13; **differs from upstream** (`UPSTREAM_DIVERGENCES.md`) | layer 2 | — |
| D20 | A DMA is a stream: src read in traversal order, zero padding inserted on the src side, nested per dimension; dst written in traversal order. `N(dst) = Π (size_i + pad_before_i + pad_after_i)` | ✅ 2026-11-13 | layer 2 | — |
| D21 | Within one DMA, a location read at stream step i and written at step j is well defined iff i ≤ j, otherwise an intra-DMA race; repeated writes to one location (dst stride 0): the last wins | ✅ 2026-11-13 | layer 2 | — |
| D22 | Footprint of an op the model does not interpret: read and write of every memref operand's whole buffer (linalg: `ins` read, `outs` read and write); its values are opaque | ✅ 2026-11-13 | layer 2 | — |
| D23 | Non-constant offsets, sizes and strides: evaluated when running; a footprint that is not known statically is the whole buffer | ✅ 2026-11-13 | layer 2 | — |
| D24 | `air.dma_memcpy_nd` without `async` is synchronous: it runs in program order, and the host waits for it | ✅ 2026-11-13; D77 withdrawn, in force again by D81 (2026-12-10) | `EventKind.dmaBlocking`, `Event.implicitDeps` | `steps_between_iff` (implicit edges) |
| D25 | A synchronous op waits only for its own dependencies, not for earlier async ops it does not name | ✅ 2026-11-13 | `extractMem` | — |
| D26 | `scf.for` iterations are issued in program order; only the tokens `iter_args` carry order iteration N+1 after N | from `docs/AIRComputeModel.md` ("an op that does not depend on `%t_prev` may begin before iteration N's `scf.yield` fires"); consistent with D3, D25 | `Veir.Air.Instance.forLoop` | — |
| D27 | **Refined by D80 (2026-12-10)**: the iterations may also run one at a time, in any order; VeIR still instantiates them overlapping and checks every order separately (D80). `scf.parallel` iterations are all concurrent; the result is the reduction of their values (`air.wait_all` joins). A blocking op (D45) inside an iteration orders only the rest of that iteration; after the loop the host waits for every iteration's blocking ops. `scf.forall` (without `shared_outs`) and `affine.parallel` (without reductions) are the same | from `docs/AIRComputeModel.md` ("all instances concurrent, tokens reduced"); blocking per iteration and `scf.forall`/`affine.parallel` ✅ 2026-11-17 ("only block this iteration"; "same as scf.parallel") | `Veir.Air.Instance.parallelIterations`, `parallelLoop`, `forallLoop`, `affineParallelLoop` | — |
| D28 | A channel's `size` is a bundle of independent subchannels (any rank); each subchannel (one index) is its own FIFO | ✅ 2026-11-13 | layer 4 | — |
| D29 | A channel is a spatial hardware stream between tiles. Without `broadcast_shape` it is one-to-one; with it, every put is consumed by N gets at different tiles, simultaneously. With `dest`, a packet flow routes each put to one destination chosen at run time | ✅ 2026-11-13 | layer 4 | — |
| D30 | **Refined by D81 (2026-12-10)**: an element is buffered (unbounded) iff its put is sync; from an async put it is a rendezvous (no buffer, so backpressure deadlock is possible), its get sync or not. Was: buffered if either of its ends is sync, a rendezvous if both are async | ✅ 2026-11-13; refined by D81 (2026-12-10): an element is buffered iff its put is sync; from an async put it is a rendezvous, its get sync or not | layer 4 | — |
| D31 | Padding: a put inserts zeros into the stream (as D20); a get writes zeros to the padded positions of its destination and takes the rest from the stream | ✅ 2026-11-13 | layer 4 | — |
| D32 | All channel types (`npu_dma_stream`, `npu_dma_packet`, `npu_cascade`, `npu_mmio`, `gpu_*`) have this semantics | ✅ 2026-11-13 | layer 4 | — |
| D33 | Two endpoints on the same subchannel, in the same direction, with no token path between them, are an error (a channel FIFO-order race) | ✅ 2026-11-13 | layer 4 | — |
| D34 | A subchannel is a stream of elements: puts and gets need not pair one to one; the i-th element put is the i-th element got. Elements no get takes leave an async put stuck (backpressure) | ✅ 2026-11-13 | layer 4 | — |
| D35 | A sync `channel.put`/`channel.get` is a blocking event (as D24) | ✅ 2026-11-13; D77 withdrawn, in force again by D81 (2026-12-10) | layer 4 | — |
| D36 | What a transfer orders, for memory: (a) within the transfer, a location read at stream step i and written at step j is defined iff i ≤ j; (b) a get's completion orders everything after it after the feeding put's reads of the elements it received | (a) ✅ 2026-11-13; (b) ✅ 2026-11-13 ("this is why dependency canonicalization's transitive reduction holds"); **(b) withdrawn 2026-12-10, see D82** | `Veir.Air.Channels.raceEdges` | — |
| D37 | Instances: `herd` tiles and `segment` instances all run concurrently; `launch` instances may run in parallel or in any sequential order, so instances of one launch must not communicate (a channel between two of them is an error) | ✅ 2026-11-14 | layer 5 | — |
| D38 | When a hierarchy op's token fires: after every event inside it, in every instance, has finished, including events nothing inside awaits (unlike `func.return`, D5). Conflicts with `channel_drain_hierarchy.mlir` under D30 | ✅ 2026-11-14 (reading (i), "I lean toward this"; reconfirmed "stick with (i)" after seeing that NPU erases segment tokens); `channel_drain_hierarchy.mlir`'s output then deadlocks | layer 5 | — |
| D39 | A hierarchy op's dependencies gate the start of every instance; without a result it is blocking (as D24); a sync op inside an instance blocks only that instance | ✅ 2026-11-14; D77 withdrawn, in force again by D81 (2026-12-10) | layer 5 | — |
| D40 | `memref.alloc` inside a body is private to each instance (each herd tile has its own L1 buffer); kernel operands are passed by reference (the same buffer as outside) | ✅ 2026-11-14 | layer 5 | — |
| D41 | A hierarchy op's memory footprint, for races, is the union of the events inside it (precise), not every buffer in its `args` (what `air-dependency` assumes) | ✅ 2026-11-14 | layer 5 | — |
| D42 | A token passed into a body through `args` is the outer event; inner events listing it wait for it | ✅ 2026-11-14 | layer 5 | — |
| D43 | `air.rank` follows the same rules as `segment`/`herd` (D37-D42): its instances (ranks, e.g. GPUs) run concurrently | ✅ 2026-11-14 ("should follow the same rules as the herd/segment hierarchy") | layer 5 | — |
| D44 | `affinity`/`concurrency` token lists are refused: not implemented in AIR (D9) | ✅ 2026-11-14 | layer 5 | — |
| D45 | An op without `async` that is not otherwise an event (`memref.dealloc`, `linalg.*`, `func.call`, `memref.copy`, ... at host level or in a hierarchy body) is a blocking event, in program order, as D24/D35 ("yes, treat it as a blocking event") | ✅ 2026-11-14; D77 withdrawn, in force again by D81 (2026-12-10) | layer 5 | — |
| D46 | An L1 alloc outside a herd is **one buffer, always**: never one copy per core. A tile's L1 is private to it, except that on npu1 and npu2 two adjacent tiles can access one L1; that is the only way two cores share an L1 buffer, and npu3 has none. An element that more than one core accesses is realizable only there, or on one tile over time (herds of one name, D78). Per-core data is written in one of two ways: (i) data used within one herd is allocated inside the herd (D40); (ii) data the same cores keep across herds of one name is allocated outside them with the herd's sizes as leading dimensions, each core accessing its own slice by tile index. Lowering (ii) gives each tile its slice (a partition), not a copy of the buffer. `air.shrinkage` has no meaning | ✅ 2026-11-14 ("A"); rewritten 2026-12-28 ("an alloc outside a herd is always one buffer"; "same-name herds are the same tiles at different times; different-name herds share an L1 address only if their tiles are adjacent") | layer 5; kernel operands passed by reference in `hierarchyInstance` | — |
| D47 | An L1 buffer allocated outside a herd is one buffer (D46). Cores that touch a common element of it, one of them writing, must be ordered by tokens (D82); otherwise they race, and the program is **invalid**. Whether more than one core can access it at all depends on the device, not on the semantics: only cores on adjacent tiles of npu1 or npu2 can share an L1 buffer. A buffer that cores which cannot share an L1 both access, reading or writing, cannot be lowered: the compiler reports an error, and does not give each core a copy. The model checks the first part (races); placement and lowering check the second | ✅ 2026-11-14 ("(a)"); rewritten 2026-12-28 (D72 withdrawn; "two different tiles share one L1 only as adjacent tiles on npu1/npu2; npu3 has no such sharing") | races (D82); device part not encoded | — |
| D48 | `air-to-aie` test inputs that put a sync `channel.get` in a segment before the herd feeding it are lowering fixtures, not valid programs; D35 stands (they deadlock under it) | ✅ 2026-11-14 ("a, those are just how the lowering tests are written") | sweep verdicts `async bad` | — |
| D49 | (1) `air.custom` is an event (async with a result, blocking without), reading and writing each memref operand whole, opaque values. (2) `memref.alloc {air.symmetric}` belongs in an `air.rank` body: one buffer per rank, a family. (3) A cross-rank DMA side (`src_rank`/`dst_rank` = R) addresses rank R's buffer of the family; ranks are ordered only through channels. (4) `air.translate %src, %from, %to` is rank `%to`'s buffer of `%src`'s family, `%src` must be rank `%from`'s; heap bases play no part | ✅ 2026-11-14 ("1 2 3 4 are all correct") | `Instance.lean`: `symmetricBuffer`, `peerBuffer`, `translateInstance`, `customInstance` | — |
| D50 | On a channel whose every dimension has size 1 (e.g. `[1, 1]`), an endpoint with no indices (`@C[]`) names subchannel `[0, ..., 0]`, as `aircc` connects them | ✅ 2026-11-14 ("D50 is correct") | `channelInstance` | — |
| D51 | Whether a transfer is buffered (D30) is decided per element. **Refined by D81 (2026-12-10)**: an element is buffered iff its put is sync (was: iff its put or its get is sync, a missing end counting as async). Within one subchannel elements are FIFO: none enters before, or leaves before, the one ahead of it | ✅ 2026-11-14 ("OK"); refined by D81 (2026-12-10): an element is buffered iff its put is sync; from an async put it is a rendezvous, its get sync or not | `Veir.Air.ChanSem` (`Elem.buffered`, `En`) | `Chan.completes_from_anywhere`, `Chan.check_true`, `Chan.check_false`, `Chan.deterministic` |
| D52 | Puts from different subchannels routed (`dest`, packet flows) to one destination with no token order between them: each put's elements arrive contiguously, the puts in any order (T8 at the AIE level). Not an error: the order can be dynamic and unknowable at compile time | ✅ 2026-11-15 ("B, because the order may be dynamic and cannot be known in advance at compile time") | not yet encoded (refused by `ChanGlue`) | — |
| D53 | A broadcast (a put feeding several slots) is buffered iff its put is sync. From an async put it is a rendezvous with every get at once (D29), whether those gets are sync or async: as the hardware broadcasts, with no buffer. A get's being sync only orders its own side (D35). D51 stays for point-to-point transfers | ✅ 2026-11-15 ("choose (ii), follow the hardware"); D77 withdrawn; as D81 (2026-12-10) | `ChanGlue.chanModel` | `Chan.*` theorems |
| D54 | `air.channel.issue` (#2261) with the channel op tagged `air.device_issue`: points 1-5 below | ✅ 2026-11-15 ("correct") | `Instance.issueInstance`, pairing in `analyzeChannels`, run-time offset in `ChanGlue`; `air.device_issue_count` > 1 refused | `Chan.*` theorems (the issue is an event; the transfer waits for it) |
| D55 | A sync channel op tagged `air.device_issue` appears only in tests of the split pass alone (aircc runs `air-dependency` before `air-dma-to-channel`, so real tagged ops are async): those are lowering fixtures, not programs, as D48; D35 stands (they deadlock) | ✅ 2026-11-15 ("D55 agreed") | D35 | — |
| D56 | Each `air.launch` instance has its own streams; instances run in parallel and do not communicate (D37). Lowering the launch to one `scf.for` over its instances (one stream, in order) is an implementation, for a small NPU | ✅ 2026-11-15 ("in theory we want each element of the launch to be its own stream, with elements running in parallel; in practice the NPU is very small, so we lower the launch to scf.for") | streams keyed by launch instance (`ChanGlue.streamsOf`, `analyzeChannels`) | `Chan.*` theorems |
| D57 | A bare op (e.g. `arith.index_cast`) using an `air.execute` result is ordered after that execute only by a token path (D4 stands); with none, the program is wrong. `air-dependency` leaving index arithmetic on execute results without a token is its bug | ✅ 2026-11-15 ("D57: choose a") | D4, D45 (results as memory: a race) | `Chan.raceFree_of_racesOk` |
| D58 | `air.device_issue_count = N`: the tagged op is N transfers, the k-th started by the k-th issue; its token fires once all N have finished. The N transfers are in order, each after the one before (as the loop of puts they come from) | ✅ 2026-11-15 ("the count means all of them complete"; chaining "(a)") | `Instance.channelInstance` | `Chan.*` theorems |
| D59 | Control flow decided by values events compute (loop bounds, branch conditions read from data on the device) is checked per concrete input: the user gives the host arguments' contents; the model runs the program and instantiates each such loop or branch once the value deciding it is computed. That value is well defined only if the part before it is race-free (then it is unique, `Chan.outcome_uniqueH`); a race there is reported and stops. Verdicts hold for that input | ✅ 2026-11-15 ("OK, agreed") | `Instance.controlEnv` (decision events, cut), `Running.instantiateRunning` (rounds), `--mem` for memref contents | `Chan.decision_readsRF`, `Chan.value_after_writer` (every execution reads the values used, when the whole program completes race-free) |
| D60 | A loop bound or branch condition (`scf.for`, `scf.parallel`, `scf.if`, `affine.if`, `scf.index_switch`) that is an `air.execute` result (or computed from one) is read by the control op when the host reaches it: a blocking event, ordered after the execute only by tokens or earlier blocking ops, as D45 and D57. With no such path, the read is a race | ✅ 2026-11-15 ("(a), same as D45/D57") | `EventKind.decide`, `Instance.controlEnv` | `Chan.raceFree_of_racesOk`, `Chan.decision_readsRF` |
| D61 | `air.refeed_count = N` on a put is N sends of its pattern, in order, its token firing after the last: the loop of N puts `air-annotate-refeed` collapsed. The count is the put's own, else its channel declaration's, or the one on the `memref.alloc` of the buffer it sends (an L2 producer). The channel's count does not apply to a get; a get's own count is D87. A counted buffer sent by more than one put is refused (the count is their sum, and each put's share is unknown) | ✅ 2026-11-17 (derived from the compiled IR, as asked: "can you figure this out from the actual ir stack compiled from llms that use this pattern?"); see the D61 section | `Instance.channelInstance`, `Instance.recordRefeed` | `Chan.*` theorems (the sends are ordinary transfers) |
| D62 | An offset, size or stride of a transfer (channel or DMA) that an event computes is checked per concrete input, as D59: the program is instantiated with the value the execution computes, and the transfer reads that result as it starts. `Chan.decision_readsRF` then proves every execution reads that value; otherwise the verdicts are for this input and this is said. A value no execution proposes (including when no channel model can be built, D33) stays over-approximated (D23: the transfer may touch its whole buffer) | ✅ 2026-11-18 ("use option A") | `Instance.transferValues`, `IProgram.offsets`, `ChanModel.decisionsOk` | `Chan.decision_readsRF` |
| D63 | An unranked memref (`memref<*xT>`) is a bare pointer: positions from its start, with no upper bound. Its extent is one past the largest position an access known before running reaches (at least 1); an access whose positions are not known (D23) is that whole extent. A `memref.cast` of it to a static shape is that shape's elements from its start; a `memref.reinterpret_cast` of it addresses it with no upper bound. As a whole transfer end it has no length and is refused | ✅ 2026-11-18 ("this memref is a bare pointer") | `parseMemRefType` (`MemRefType.unranked`), `MemRefType.inBounds`, `IProgram.sizeBarePointers`, `viewPositions` | `Chan.*` theorems (positions are ordinary positions) |
| D64 | `dest` on a put whose channel has no `broadcast_shape`: the channel has one consumer, at index 0; `dest` = 0 names it, any other value names nothing and is refused | ✅ 2026-11-20 ("only dest = 0") | `Channels.feedSlots` | `Chan.*` theorems |
| D65 | Offsets, sizes and strides of different lengths are padded in front to the longest, as AIR's `canonicalizeAIRDmaOperands` does: offsets with 0, sizes with 1, strides with the memref's element count | ✅ 2026-11-20 ("pad in front, as AIR's canonicalization") | `DmaSide.padFront` (`decodeDma`, `channelInstance`) | `Chan.*` theorems; footprints |
| D66 | Blocking `air.wait_all`s that begin an `air.execute`'s body make the whole execute wait for their tokens: they are its dependencies. A token anywhere else in the body (after an op, or as a loop's iteration argument) is refused | ✅ 2026-11-20 ("the wait is a dependency of the execute") | `executeInstance` | graph and race theorems |
| D67 | A transfer size that a scalar argument not given decides is positive; `races` tries 1, 2 and 3, each verdict proven for its value, and claims nothing for other values unless one of them refutes "every value" | ✅ 2026-11-20 ("only positive sizes are legal") | `ArgSplit.sizeSamples`, `cmdRaces` | per value: `Chan.*` theorems |
| D68 | A function memref argument with dynamic dimensions has the shape it is cast to (`memref.cast` to a static type) or copied to or from (`memref.copy` with a static memref), directly or through hierarchy `args`; all of them must agree. Upstream semantics: a mismatch is undefined behaviour | ✅ 2026-11-20 ("cast gives the shape"; copy added, same upstream rule) | `castShapeOf`, `instantiate` | footprints; `Chan.*` theorems |
| D69 | `memref.alloc` with dynamic sizes has the sizes it is instantiated with; one not known before running is refused, and one from a scalar argument not given is tried with sample values (D67) | ✅ 2026-11-20 | `allocDims`, `ArgSplit.sizeArgs` | footprints |
| D70 | A function memref argument whose only dynamic dimension is the leading one, with no cast or copy fixing it, is a bare pointer in that dimension (D63): whole rows up to the furthest access known before running. A whole transfer of it has no length and is refused; inner dynamic dimensions are refused | ✅ 2026-11-20 | `parseMemRefType` (`leadingBare`), `IProgram.sizeBarePointers` | footprints |
| D71 | Where AIR's patterns become mlir-aie's format: only at the AIR -> AIE boundary (air-to-aie for tile and memtile BDs, airrt-to-npu for shim BDs), through one shared conversion (`viewStart + Σ o_d · s_d` and the dimensions as `bd_dim_layout`). Every pass before it, including the ones that reshape patterns for hardware limits, keeps AIR's semantics (D14, D14c) and must preserve it; mlir-aie's ops keep their own semantics | ✅ 2026-11-20 (design decision for AIR) | (AIR side; VeIR checks passes before the boundary with its AIR model, after it with its AIE model) | — |
| D22a | Refinement of D22 (2026-11-14): `memref.copy` between whole buffers (no view, no strided layout, equal sizes) copies element by element, as upstream MLIR defines it. Its footprint is unchanged (reads the source, writes the destination); other uninterpreted ops stay opaque | upstream semantics; no AIR decision involved | `finishExecute` | — |
| D22b | Refinement of D22 (2026-11-20): a linalg op or `memref.copy` whose memref operands' element positions are all known before running (buffers, and views of them) reads only those elements and writes only those of what it writes (`outs`, the copy's target), as upstream defines them; `memref.copy` copies element by element in order. Footprint and effect use the same positions (`IProgram.bodyPositions`). Other uninterpreted ops, and operands whose positions are not known, stay whole buffers | ✅ 2026-11-20 ("only the views' elements") | `bodyPositions`, `finishExecute`, `footprintsR` | footprints; `deterministic` (framing) |
| D22c | Refinement of D22 (2026-11-20), upstream semantics: `bufferization.to_tensor %b` is a snapshot of `%b`'s elements when it runs, a buffer of its own; `bufferization.materialize_in_destination %t in %d` writes `%t`'s elements into `%d` (a buffer or a view whose positions are known), in order. `memref.copy` between operands whose positions are known copies element by element (D22a, D22b). Footprint and effect use the same positions | upstream semantics; no AIR decision involved | `copyLike`, `bodyPositions`, `finishExecute`, `footprintsR` | footprints |
| D22d | Refinement of D22 (2026-12-02), upstream semantics (`LinalgOp::payloadUsesValueFromOperand`, as the op's memory effects use it): a linalg op reads an `outs` operand only when its payload uses that operand's block argument; `linalg.fill` writes its output without reading it | from upstream MLIR | `unreadOutputs` (footprints and effects) | `Chan.deterministic` (framing) |
| D72 | Withdrawn 2026-12-28: an alloc outside a herd is never a copy per core (D46). (It gave each core a copy of a buffer every core wrote before reading.) | ❌ 2026-12-28 | removed (`scratchHerds`, `Chan.scratch_irrelevant_of_killsOk`) | — |
| D73 | Which buffer a value of an `air.execute` or synchronous op body names does not depend on the state: an earlier event's memref result names the buffer the extraction records for it (`resultBufs`), once that result is available; a value loaded from memory, or a result with no buffer recorded, names none. The model's own choice (2026-12-03): on valid IR the buffers are the same, and the footprint names exactly these | ✅ 2026-12-03 ("do A") | `IProgram.resolveIn`, `IProgram.bufAt`, `noBuf`, `IProgram.finishDma` | `labelFramed_finish_execute`, `labelFramed_finish_wholeDma` |
| D74 | Refinement of D70 (2026-12-03): a DMA whose pattern is not known before running faults on a position past the extent of a bare pointer known before running, as `memref.load` and `memref.store` do; its footprint is then the whole buffer within that extent | ✅ 2026-12-03 ("agree with D74") | `checkExtent`, `IProgram.dmaPlan` | `labelFramed_finish_wholeDma` |
| D75 | A hierarchy op's body runs once per instance; it is not repeated to drain transfers its other end still has. A program whose puts send more elements than the matching gets take (or the reverse) is not valid AIR, even if a lowering that keeps cores and DMAs running would complete it; it deadlocks here | ✅ 2026-12-04 ("not allowed": a design may not rely on persistence to consume extra elements) | — | `Chan.checkH_false` (deadlock) |
| D76 | Refinement of D56 (2026-12-04): each instance of an `air.segment` (its `unroll` indices) also has its own streams for the channels whose endpoints are all inside it, as each `air.launch` instance does; endpoints in two segment instances never share a subchannel | ✅ 2026-12-04 ("segment instances each have their own streams"); implementation aligned 2026-12-15: a channel with endpoints in two segment ops is the launch instance's (was split per segment and reported as a deadlock; `formal/test/d76.mlir`) | — (model change pending: endpoint instance key) | `Chan.*` theorems (per stream) |
| D77 | **Not semantics** (withdrawn 2026-12-10, D81): the rules an order derived from conflicts must follow, i.e. what `air-dependency` may do when it turns line-by-line code into tokens. Event `u` before `v`, one of them written without `async`, gets an edge when they conflict on memory, when `v` reads a result of `u` (D62), or when they are transfers of one direction on one subchannel (D33); never between the two ends of a transfer; between the events themselves, not whole hierarchy ops (mlir-air #2551); not across instances of a concurrent op, nor across an async hierarchy op. When these edges order the two ends of a transfer through a third op, the program needs a real buffer (D81): the compiler copies or rejects it. The result must equal the line-by-line program's (D81) | ✅ 2026-12-09 as semantics; withdrawn and kept as optimisation rules 2026-12-10 | `Veir.Air.Derive` (`IProgram.deriveOrder`, not applied by the instantiation) | `IProgram.deriveOrder_reach_iff` |
| D78 | Herds of one name (`sym_name`) and one shape are phases of one herd, on the same cores (as mlir-air assumes, `AIRMiscPasses.cpp`: "different time phases of the same physical herd"). An L1 buffer allocated outside them is one buffer (D46); state a core keeps from one phase to the next is written as (ii) of D46, a slice per core. Phases not ordered by tokens race on it | ✅ 2026-12-10 (raised by the Gemma4 Triton-fused prefill: per-core state across prologue/body/epilogue herds); copy per core withdrawn 2026-12-28 | `formal/test/d78.mlir` | — |
| D81 | An op written without `async` runs line by line (D24, D35, D39, D45 again). A synchronous put completes when its data is handed to the channel: its elements are buffered, and later writes to its source do not change what is sent. A synchronous get completes when it has all its elements. A put from an async op is a rendezvous, its get sync or not; a broadcast from it meets every get at once (D29, D53). Elements of synchronous puts that no get takes are left in the channel: an error (D75). A front-end program must be correct under this reading; `air-dependency`, which runs non-conflicting ops in parallel, is an optimisation that must give the same result | ✅ 2026-12-10 (agreed with the author of the upstream draft: a synchronous put does not block; a launch-body get written before the segment that produces its data, as in test/xrt 30, is a bug) | `Veir.Air.Instance.pushEvent`, `IProgram.chanModel` (`buffered`) | `Chan.check_true`, `Chan.check_false` |
| D82 | Tokens are the only order between events, for memory. A channel moves data from a put to its gets and orders nothing beyond its two ends: a get having completed does not order anything after the feeding put's reads (D36b withdrawn). Two events that touch a common element, one writing it, must be ordered by a token path (program order of synchronous ops included, D81), unless they are the two ends of one transfer, which the channel orders element by element (D36a). An op that needs a put to have read its source holds a token path to that put | ✅ 2026-12-10 (from the upstream-draft review: passes that reason over tokens and each op's own effects stay generic; mlir-air #2551's two bugs came from orders carried by channels) | `Veir.Air.TokRace` (`TokRaceFree`, `tokRaceFreeB`), `Exe/AirVeir.lean` (`raceLines`) | `TokRace.tokRaceFree_of_tokRaceFreeB` |
| D83 | A channel op's indices name a subchannel that exists: each index of a put within the channel's `size`, each index of a get within its `broadcast_shape` (`size` when it has none). An index outside names no subchannel and the program is not valid AIR; it is refused, not run as a get no put feeds | ✅ 2026-12-12 ("A": out-of-range = invalid) | `channelInstance` | — |
| D84 | Refinement of D22/D22b: a `func.call` reads and writes only the elements of the memrefs it is passed (all of them, read and written), when their positions are known before running: its callee reaches memory only through them (upstream: an access outside a memref's elements is undefined). Operands whose positions are not known stay whole buffers | ✅ 2026-12-13 ("as recommended") | `elementwiseOp` (`opKind` `.elementwise`) | footprints; `deterministic` (framing) |
| D85 | Extension of D58: `air.device_issue_count = 0` (an op whose starts `air-dma-to-channel` cannot count: a run-time trip count, or a condition around a start in a loop) makes the tagged op as many transfers as the `air.channel.issue`s of its id that run in its launch instance, in order, each started by the next issue; its token waits for all of them, as D58's | ✅ 2026-12-13 ("as recommended") | `instantiate` (counts the issues, then instantiates again), `channelInstance` | `Chan.*` theorems |
| D86 | What waiting on a token guarantees in every execution, for a pass that drops a dependency another one implies (`air-dependency-canonicalize`): an async op's token, everything its dependencies' tokens guarantee and those tokens; a branch op's token (`scf.if`, `scf.index_switch`, `affine.if`), only what the token every region yields guarantees, in each region; an `scf.for` iteration argument, its initial token's guarantee, kept from one iteration to the next only where the yielded token waits for the iteration argument (D26), else only what the yield waits for too; the loop's token, what its iteration argument guarantees; an `scf.parallel`'s token, its initial token and what that guarantees. A dependency may be dropped only when another dependency of the same op guarantees it. A union of all regions' edges, or a loop assumed to wait for its initial token in every iteration, is not such a guarantee | ✅ 2026-12-23 ("OK": branch = intersection over regions; loop per D26) | — (static, `TokPrune`) | `TokPrune.*` theorems |
| D87 | `air.refeed_count = N` on an L2 get (into memory space 1) is N receives of its pattern into the same place, in order, its token firing after the last: the loop of N gets `air-opt-memtile-dma-bds` folds, keeping N; the memtile's descriptor repeats for them, so the lowering does not count it. The channel's count does not apply to a get. A count on a get outside L2 is refused (a core takes its lock once). Replaces D61's "a get is unaffected" for a get's own count | ✅ 2026-12-25 ("option 1, reuse air.refeed_count") | `Instance.channelInstance` | `Chan.*` theorems (the receives are ordinary transfers) |
| D88 | Refinement of D22, upstream semantics: `vector.transfer_read` reads its memref and writes none (upstream `MemoryEffects::Read`); its result stays opaque. Its footprint reads the whole buffer, as D22's other ops do; `vector.transfer_write` stays a D22 op (reads and writes its memref) | upstream semantics; no AIR decision involved | `writtenBuffers` | footprints |
| D89 | A host chain: an `air.channel.issue` marked `air.host_chain`, with the channel ops tagged `air.host_chain = i`, its `issue_id`. Unlike D54, one issue serves every transfer of those ops in its launch instance: each takes the issue's `length` as D54 (3) says, and moves no element before the issue has run. One such issue per id and launch instance; its `count`, when given, is the number of those transfers, and any other number is an error. One id is a host chain's or D54's, not both | ✅ 2026-12-29 ("write it", after the host-chain draft) | `Instance.issueInstance`, `Instance.channelInstance`, pairing in `analyzeChannels` | `Chan.*` theorems (the issue is an event; each transfer waits for it) |
| D90 | A counting token bound to a buffer: `air.token.alloc %m {init = n}` (`!air.token`), taken by `air.token.acquire %t {amount = v}` (waits until the count is at least v, then subtracts v) and given back by `air.token.release %t {amount = v}` (adds v), each sync (blocking) or async (its token fires once done). A token's acquires are ordered by tokens, and so are its releases (else an error, as D33); each acquire then waits for the release after which the initial count and the amounts released cover the amounts acquired up to it. Everything ordered before that release is ordered before everything ordered after the acquire, as by a token path (as AIE locks do: a core runs in program order, T1, T4). An acquire never covered, or a cycle of waits, deadlocks. Device: `%m` and every core and DMA using its tokens must be adjacent tiles on npu1/npu2, else a compile error (D47) | ✅ 2026-12-29 ("all three agreed": separate acquire/release ops; `!air.token` from `air.token.alloc` bound to a memref; acquires ordered, releases ordered) | `Instance` (`air.token.*` events), `IProgram.withTokens` (pairing, waits, renumbering) | `Chan.*` theorems (the waits are graph edges) |
| D80 | `scf.parallel`, `scf.forall` and `affine.parallel` mean what upstream says: the iterations may run in any order, overlapping or one at a time (D27 said all at once). Run one at a time in an order, each iteration waits for the blocking ops of the iterations before it, so a program must complete in every such order: a blocking op that needs an event of another iteration of a loop it is in, or of another loop's iteration that in turn waits, deadlocks in some order. Concurrency is only `air.herd`'s and `air.segment`'s (D37) | ✅ 2026-12-10 (from the upstream-draft review: AIR's loops follow upstream's meaning) | `Veir.Air.Permute` (`serialize`, `Gss`, `gssOkB`), `Exe/AirVeir.lean` (`d80Lines`) | `Chan.d80_free`, `Chan.d80_free_chunked`, `Chan.d80_deadlock`, `Chan.d80_deadlock_chunked`, `Chan.serialize_completes` |

## D1. Blocking `air.wait_all` ✅

`air.wait_all` without `async` (and so without a result) blocks the host until its dependencies are
done. Nothing after it is issued before that, so every later event waits for it although no operand
says so.

```mlir
air.wait_all [%a]
%b = air.execute { ... }   // waits for %a, through the blocking wait
```

## D2. `air.wait_all async` ✅

`air.wait_all async [...]` does not block. It is an event that completes once its dependencies are
done.

## D3. Unordered async ops ✅

Two async ops with no token path between them may run in either order and may overlap. Having
its dependencies met allows an op to start; it does not force it to.

## D4. Using a value requires a token path ✅

A use of an `air.execute` result need not name that execute's token directly. The canonicalizer
removes the direct edge when an intermediate op already orders the two:

```mlir
%t, %v = air.execute -> (i32) { ... }
%m = air.execute [%t] { use %v }     // depends on %t
%u = air.execute [%m] { use %v }     // uses %v; ordered after %t through %m
```

There must be a token path, direct or transitive, from the producer to every user. A program
without one is wrong: the `air-dependency` pass should have created the path. The model reports
that program as a data race: `air-veir graph` warns, and any schedule that runs the user first
faults. Since the reduction preserves reachability (`reach_reduce_iff`), it can never create such
a race.

## D5. `func.return` does not wait ✅

A function may return while events it issued are still outstanding. Returning a token hands the
wait to the caller:

```mlir
func.func @wait() -> !air.async.token {
  %e = air.wait_all async [...]
  return %e : !air.async.token    // does not wait for %e
}
```

`func.return` is not an event, and a complete trace runs every event to completion. Once calls
are modelled, the caller will see the returned token as a dependency it may wait for.

(History: this reading was first questioned, then confirmed the same day.)

## D6. Memory conflicts must be ordered ✅

When several `air.execute`s (and later DMAs) access the same memory, the `air-dependency` pass is
responsible for adding token edges, direct or transitive, that order every RAW, WAR and WAW pair
of accesses. Reads after reads need no ordering. This matches
`mlir/lib/Transform/AIRDependency.cpp`, which detects RAW and WAW/WAR (lines 255–291). A conflict
left unordered is a program error.

**Confirmed 2026-11-13:** every RAW, WAR and WAW between accesses to the same memory addresses
must be registered as a dependency, and catching all of them is `air-dependency`'s job. "Same
addresses" means the footprints overlap. `air-dependency` currently compares start addresses
instead, which misses overlapping accesses of different shapes.

**Consequence for the model, once memory is added.** An unordered conflict will be a race,
reported as a fault, not given a meaning. For race-free programs, non-conflicting bodies commute,
so how event bodies interleave cannot change the result. That is what makes D7 safe.

## D7. Effects of an `air.execute` take place at its finish ❓ (awaits a proof)

The model applies a body's effects atomically when the event finishes. For pure `arith` bodies
this is unobservable. With memory, D6 makes it sound: in a race-free program, two bodies that may
run at the same time access no memory in conflict, so any interleaving of their steps has the
same effect as running one and then the other. This needs no further input from the AIR
developers. It becomes ✅ when the memory model is added and that commutation argument is proven:
fine-grained interleavings of race-free programs equal atomic ones.

## D8. Terminator/result mismatch is a bug ✅

`air.execute -> (index)` whose terminator yields an `i32`, or yields nothing, is accepted by
`ExecuteOp::verify`. That is a verifier bug. VeIR's structure check mirrors AIR's for now, and
`extract` refuses the op.

## D9. `!air.token` and affinity/concurrency lists are planned ✅

`docs/AIRComputeModel.md`'s `!air.token`, `air.token.alloc` and the three token lists
(`dependency`, `affinity`, `concurrency`) are planned. The model must leave room for them:
- **`dependency`** is the ordering modelled now (`Reach`).
- **`affinity`** is a constraint on resources. It implies disjoint lifetimes, so at least
  "not overlapping".
- **`concurrency`** requires overlapping lifetimes. That is a *liveness* requirement, which the
  current model can state (`start`/`finish` labels give lifetimes) but does not yet constrain.
  Note that it can deadlock with dependencies, and with resources.

## D10. `air-dependency-canonicalize` is an exact transitive reduction ✅

The pass computes the minimal dependency graph: it removes exactly the edges implied by other
paths, and no others. An output that also dropped an edge not implied by another path would be a
bug, and `air-veir check` rejects it.

## D11. Function-level constants

`arith.constant` in the function body is evaluated before any event. It is pure, so when it runs
cannot be observed. This is a modelling convenience, not a semantic decision.

## D12. Dependencies are waited for before an op starts ✅

`air.dma_memcpy_nd async [%t]` starts reading and writing only after `%t` completes, like every
other async op (D3, `Ready`). The lowering (`air-to-std`) may implement this differently, by
folding a channel op's dependencies into its completion event, but that is the lowering's
business: the AIR semantics is start-after.

## D13. A DMA is just another async op that touches memory ✅

There is no special DMA timing model. A DMA, like an `air.execute`, is an async op with a read
footprint (src) and a write footprint (dst). The program is correct when every pair of ops whose
footprints share an address, with at least one write (RAW, WAR, WAW; D6), is ordered by a token
path. The `air-dependency` pass is what creates those edges.

**Rejected:** my proposal to model when, inside [start, finish], a DMA touches memory, and to
forbid unordered accesses during that window. Under D6 an unordered conflicting pair is an error
whatever the timing, so the window adds nothing.

Consequence: once a program is race-free, applying each op's effect atomically at its finish
(D7) cannot be told apart from any interleaving. Layer 2 proves that.

## D14. How an access pattern addresses memory ✅ (for now)

The answer was: "follow the upstream MLIR memref.subview format exactly". The code uses a different
convention, consistently:
- `getLinearAccessRange` (`Util.h`): "the offset counts in units of that dimension's stride";
- `AIRToAIESchedulingUtils.cpp:194`: `one_d_offset += offset * stride_i`;
- `AIRRtToNpuPass.cpp:935`: `offset = sum(offsets[i] * strides[i])`.

That is, element `k` of the pattern is at linear position `Σ (offsets[i] + k[i]) · strides[i]`
of the underlying buffer, where `strides` are linear element strides, and the number of
dimensions need not equal the memref's rank. `memref.subview` instead puts element `k` at source
coordinates `offsets[i] + k[i] · strides[i]`, linearised by the source's layout, with one entry per
dimension of the source. The two agree when the subview strides are 1 and AIR's strides are the
layout strides; they differ otherwise. Pending: which one is AIR's semantics?

**Measured 2026-11-13.**
- `memref.subview %m[4] [4] [2]` on `memref<16xi32>` has layout `strided<[2], offset: 4>`
  (elements 4, 6, 8, 10). MLIR's verifier rejects `offset: 8`.
- AIR's `airrt-to-npu` lowers offsets `[4]`, sizes `[4]`, strides `[2]` to
  `aie.dma_bd(... offset = 8 ...)` (elements 8, 10, 12, 14).
- mlir-aie (`35fa6b1`, the pinned version) does the same as AIR in its implementation:
  `NpuDmaMemcpyNdOp::getOffsetInBytes` computes `Σ offsets[i]·strides[i]`, and `aie-opt
  --aie-dma-to-npu` patches 32 bytes for the 1-D example and 72 for the 2-D one.
- mlir-aie's **documentation** of that op describes the shape-relative, subview-like reading (16
  and 40 bytes). The doc contradicts the implementation: tracked as AIE-001.

So the whole toolchain implements "offset in units of the dimension's stride". Only the
mlir-aie doc and the `memref.subview` analogy say otherwise.

**Decided 2026-11-13: follow the code's convention for now.** Whether AIR should move to
`memref.subview`'s convention in the long term is open.

AIR's own subview folding (`air-copy-to-dma`, the DMA canonicalizer) copies a subview's offsets
unchanged, as if the convention were subview's. With a non-unit step, the lowering then moves the
wrong elements.

## D15. DMA patterns ✅

- src and dst each have their own offsets, sizes and strides.
- A stride of 0 repeats that dimension (the same elements are read again).
- src and dst must describe the same number of elements, except that padding adds to dst:
  `N(dst) = N(src) + padding` (confirmed). Otherwise one side would back-pressure.
  `DmaMemcpyNdOp::verify` does not check this.
- Empty lists mean the whole memref.
- Strides count elements.

## D16. Memory spaces ✅

Memory space 0 (the default) is L3, 1 is L2, 2 is L1. At function scope (layer 2) they are
treated as disjoint address spaces, and which unit may access which level is left to the
`herd` layer.

## D17. `memref.dealloc` ✅

`memref.dealloc` ends a buffer's lifetime and conflicts with every access to the buffer. A dealloc
not ordered after every access, or an access ordered after the dealloc, is an error
(use-after-free).

This raised a suspicion: the ping-pong transformation may use a dealloc to mark the end of a
buffer's lifetime in a way that breaks this rule. Not yet investigated.

## D19. Top-level memref arguments do not alias ✅ (differs from upstream)

`func.func @f(%a: memref<16xi32>, %b: memref<16xi32>)`: `%a` and `%b` address distinct storage.
This is the assumption AIR's own code already makes (`AIRDialect.cpp:263–267`: "the AIR-domain
assumption that distinct top-level memref SSA values address distinct storage").

Upstream MLIR assumes the opposite. `LocalAliasAnalysis` returns `MayAlias` for two values with
no allocation effect. Upstream's way to state non-aliasing is `memref.distinct_objects`, under
which aliasing is undefined behaviour. Recorded for later review as
an upstream divergence.

## D20. A DMA is a stream ✅

The source side (MM2S) reads the src pattern in traversal order and emits a stream. Padding is
applied on that side: for each dimension `i`, `pad_before[i]` zeros come before and
`pad_after[i]` zeros after, nested, so a padded index is zero if any of its coordinates is in a
pad zone. The destination side (S2MM) writes the dst pattern in traversal order from the stream.
The stream has `Π (src_size_i + pad_before_i + pad_after_i)` elements, and the dst pattern must
have as many (this refines D15).

## D21. Overlap within one DMA ✅

Let location `L` be read at stream step `i` (src) and written at step `j` (dst).

The write at step `j` carries the value read at step `j`, and reads happen in order, so every read
at `i ≤ j` precedes the write at `j`. The DMA is well defined on `L` when `i ≤ j` for every such
pair: it reads the old value.

When `i > j`, whether the read comes before or after the write depends on stream buffering and
timing, so it is a race inside the DMA. This is the condition under which a forward memmove is
safe.

When the dst pattern writes a location more than once (stride 0), the last write in traversal
order wins: the destination writes in order.

## D22. Ops the model does not interpret ✅

A race needs only footprints, not values.
- **linalg ops:** `ins` are read and `outs` are read and written.
- **`memref.copy`:** reads its source and writes its target.
- **`vector.transfer_read`:** reads the whole buffer of its memref and writes none, as upstream
  declares it (D88).
- **Any other op with memref operands:** reads and writes the whole buffer of each operand. This
  is the conservative choice, which `air-dependency` also makes (`checkOperandReadOrWrite` returns
  `'w'` for an unknown op).

Values such ops produce are opaque: a deterministic function of the op and of what it read. The
determinism theorem does not depend on value semantics, so race-freedom and determinism are
still decided for programs containing them.

## D23. Non-constant offsets, sizes and strides ✅

These are needed, for example, for dynamic partial reconfiguration through control packets.
- **When running:** they are evaluated from function arguments and host arithmetic.
- **When checking races statically:** an access whose pattern is not constant is taken to cover
  its whole buffer, as `air::mayOverlap` does with an unknown range. Given concrete argument values,
  the check is exact for those values.

## D24. A DMA without `async` is synchronous ✅

"an op without async is a synchronous op; it executes in program order": the host issues it in program
order and waits for it to complete. Everything after it is therefore ordered after it, as after
a blocking `air.wait_all` (D1).

## D25. What a synchronous op waits for ✅ (A)

Does a synchronous op (a blocking `air.wait_all`, a DMA without `async`) also wait for async ops
issued before it that it does not name? Either:
- **(A)** it waits only for the tokens it lists, as D1 says for `air.wait_all`; or
- **(B)** it acts as a full barrier, waiting for everything issued before it.

The model implements (A). It matches D1, and for race checking it is the conservative choice: if
the truth is (B), (A) can report a race that cannot happen, but never misses one.

## D26. `scf.for` (from the compute model)

`docs/AIRComputeModel.md`, "`scf.for` — loop-carried token dependencies":
- "`scf.for` iterations are logically sequential in program order, but the async token model
  allows controlled overlap between consecutive iterations."
- "An op in iteration N+1 that lists `%t_prev` in its `dependency` list does not begin until
  iteration N has signaled that token. An op that does **not** depend on `%t_prev` may begin
  before iteration N's `scf.yield` fires."

**Model:** iterations are instantiated in order. Each instance captures that iteration's
induction variable and the tokens its `iter_args` received. No other ordering between
iterations is added.

`air-dependency`'s outputs chain each iteration after the previous one. In the bounded check
(`check_loops.py`), every race it leaves is within one iteration, none across.

## D27. `scf.parallel` (from the compute model)

`docs/AIRComputeModel.md`: "`scf.parallel` regions (all instances concurrent, tokens reduced)".

**Model:**
- every point of the iteration space is instantiated, with no order between them;
- the result is the fold of the `scf.reduce` regions over the iterations' values, in iteration
  order. For the `air.wait_all` joins AIR uses, the order does not matter: the result waits for
  every iteration either way.
- a blocking op inside an iteration (D45) orders only the rest of that iteration, as a sync op in
  a hierarchy instance (D39); once the loop is done, the host waits for every iteration's blocking
  ops. Before 2026-11-17 a blocking op held back every later iteration, which hid races between
  iterations (`formal/test/parallel_loops.mlir`).
- `scf.forall` and `affine.parallel` mean the same (confirmed 2026-11-17). `affine.parallel`'s
  dimension i runs from the largest of its group of `lowerBoundsMap` results to the smallest of its
  group of `upperBoundsMap` results. `scf.forall`'s `mapping` does not change the meaning;
  `shared_outs` and `affine.parallel` reductions are refused.

## D28–D32. Channels (layer 4)

Confirmed 2026-11-13:
- **D28.** `air.channel @C [4, 4]` is a bundle of 16 independent subchannels. `size` is the
  bundle's shape, not a capacity. Each subchannel is its own ordered stream.
- **D29.** A channel is a spatial, hardware, tile-to-tile stream:
  - without `broadcast_shape`, one-to-one;
  - with it, one put is consumed by N gets on different tiles at the same time, and until all N
    consume it, the put is back-pressured;
  - with `dest(%d)` (packet flow), routing is dynamic on a compile-time-determined spatial
    datapath, and each packet is delivered to the destination it selects.
- **D30.** "a channel is a FIFO without a buffer". When both ends of a transfer are async, the
  channel has no buffer: the put and the get transfer together, so a program can deadlock through
  backpressure. When either end is sync, the transfer is buffered without bound: "when the
  program reaches the put, the get on the very next line does not cause backpressure".
- **D31.** Padding is the DMA concept of D20:
  - a put's padding inserts zeros into the stream;
  - a get's padding writes zeros to the padded positions of its destination, and the get takes
    only the other positions from the stream. For example, a get of 2 elements with
    `pad_before = 1, pad_after = 1` takes 2 from the stream and writes `[0, a, b, 0]`.
- **D33.** Endpoints on one subchannel in one direction must be totally ordered by token paths.
  Two that are not are an error, as a memory race is: which elements each one moves is undefined.
- **D34.** A subchannel carries a stream of elements; a get is one DMA receiving event.
  - Puts and gets need not pair one to one: one put of 8 elements may feed two gets of 4.
  - The i-th element put (in the token order of D33) is the i-th element got.
  - Nothing is wrong as long as there is no backpressure. Elements that no get takes keep an
    async put from completing.
- **D35.** A sync put or get is a blocking event (D24): it orders everything after it in program
  order.
- **D32.** Every channel type shares this semantics; none is refused for being of another type.

- **D36.** What a transfer orders, for memory:
  - (a) Within one transfer, a location read at stream step i and written at step j is well
    defined iff i ≤ j: the write at step j carries the value read at step j, and reads happen in
    stream order. A location read after it is written (i > j) is a race.
  - (b) A get's completion orders everything after it after the feeding put's reads of the
    elements it received: "once the get completes, the put has read the elements it supplied,
    so this is safe. This is why dependency canonicalization's transitive reduction holds".

  Examples, `put async @C (%x[0..2))` and `get async @C (%x[k..k+2))` with no token between them:
  - `same_place` (k = 0): every element is read and written at the same step; race-free, x is
    unchanged.
  - `shift_down` (put reads x[1..3), get writes x[0..2)): x[1] is read at step 0, written at step
    1; race-free.
  - `shift_up` (put reads x[0..2), get writes x[1..3)): x[1] is written at step 0 and read at
    step 1; a race.

  `air-dependency` instead adds a token edge between such a put and get, which deadlocks the
  rendezvous of D30.

`docs/AIRComputeModel.md`'s `depth` attribute (default 1) does not exist, and contradicts D30.

## D54. `air.channel.issue` (✅ 2026-11-15)

Read from mlir-air `9848a566f` (the op's description in `AIR.td`, its verifier, `air-dma-to-channel`,
`eraseIssue` and `air.device_issue_count` in `AIRToAIEPass.cpp`), and confirmed:
1. A channel op tagged `air.device_issue = i` (with `air.device_issue_count = N`, default 1) and the
   `air.channel.issue` ops with `issue_id = i` together make N transfers of that channel op. The
   k-th issue starts the k-th transfer.
2. A transfer moves no element before its issue has run. Otherwise the channel op's own
   dependencies and D28-D36, D51 apply unchanged.
3. Its pattern is the tagged op's, with `offset` added to its start, in elements (after folding the
   strides, unlike D14's convention), or with `length` as its outermost extent. A whole transfer
   (no offsets, sizes or strides) is its memref's shape, row-major, so `length` is its number of
   rows (2026-12-11: it was ignored there; `test/xrt/60_host_issued_l2_length` deadlocked).
4. An async issue's token fires once the transfer is started, not finished (`eraseIssue`: what waited
   on the token waits on what the issue waited on).
5. A count of issues other than N per execution of the tagged op is an error.

## D61. `air.refeed_count` (✅ 2026-11-17, derived from the compiled IR)

Read from mlir-air `251927e6c` (`air-annotate-refeed` in `AIRMiscPasses.cpp`, `getRefeedCount`,
its uses in `AIRToAIEPass.cpp` and `AIRToAIESchedulingUtils.cpp`, the front end's `refeed` helper in
`programming_examples/fused_decode_ple`) and from the IR `aircc` compiles for dflash `qwen3_4b`
(target decode):
1. The front end writes a re-send of one unchanged buffer as an N-trip loop around one put; its
   docstring: "the consumer still sees n puts". `air-annotate-refeed` erases the loop and records N,
   on the put for a core (L1) producer, on the source `memref.alloc` for a memtile (L2) one.
2. In the dflash IR both counts (5 and 5) sit on L2 allocs, each sent by exactly one put
   (`@xnorm`, 32768 and 77824 elements a send). The consumers get 4096 elements at a time, so
   only N sends balance the stream (D34).
3. Lowered, the memtile's fill BD acquires and releases 5 on the buffer's locks and each MM2S send
   releases 1: one fill enables N sends of the whole pattern.
4. `air-to-aie` reads a count on the channel declaration for the puts (`getRefeedCount` on a
   channel op falls back to it), and leaves the consumer unchanged ("inbound release stays 1",
   `air_channel_producer_refeed.mlir`). A get's own count is D87.
5. Counts of several loops over one buffer add on its alloc; the lowering then cannot split them
   per put (`sendsPerFill` gives up) and neither can VeIR: refused.

Before D61, VeIR read such a put as one send and reported a deadlock for every balanced
re-feed program (`formal/test/d61.mlir`).

## D62. Transfer values events compute (✅ 2026-11-18)

D23 lets a transfer's offset come from an event (after `air-dependency`, index arithmetic sits in
`air.execute` regions). Over-approximating such a transfer as touching its whole buffer, per
element, made `air_split_l2_memref_no_split.mlir` list 8.6e10 elements and report races between
transfers that write disjoint parts. D62 treats these values as D59 treats loop bounds and branch
conditions: rounds propose the values (`Running.proposeValues`), the program is instantiated with
them (`Instance.transferValues`), each transfer's start reads the results (`labelFp`), and
`decisionsOk` checks the hypotheses of `Chan.decision_readsRF`: the result is written only by its
event, which finishes before the transfer starts, with the value used. `formal/test/d62.mlir`.

## D63. Unranked memrefs are bare pointers (✅ 2026-11-18)

`parseMemRefType` read `memref<*xT>` as a scalar: shape `[]`, one element, element type `*xT`.
Every access past position 0 was then reported out of bounds (16 lit modules, for instance
`dma_to_channel_l3_memory_order.mlir`); before D62, a transfer whose offset an event computes hid
this behind D23's whole-buffer footprint (`air_shimcpy_to_npu.mlir` @func18, @func19).

As a bare pointer it has no size, so only `p >= 0` is checked. The model still needs a finite
extent, for the whole-buffer footprints of D22/D23 and for the initial contents of arguments:
`IProgram.sizeBarePointers` takes one past the largest position any access known before running
reaches. Races do not depend on that choice: every access known before running lies below the
extent, so an access whose positions are not known, taken as the whole extent, meets each of them,
and two such accesses meet at position 0. A position computed when running (D23, D54) past the
extent reads an undefined value. `formal/test/d63.mlir`.

## D77. Rules for an order derived from conflicts (semantics 2026-12-09; withdrawn 2026-12-10)

D77 first made these rules the meaning of ops written without `async`. That is withdrawn (D81): a
program means what it does run line by line, and the front-end programs D77 was meant to accept
(test/xrt 30, 56, 57: a get written before the segment that produces its data) are bugs. What
remains is a set of rules for turning line-by-line code into an async program, an optimisation
whose result must equal the line-by-line program's. No pass is claimed to follow them, and
`air-veir` does not apply them:

1. Event `u` before `v` in program order, at least one of them written without `async`, gets an
   edge `u → v` when they touch a common element and one writes it, when `u` is written without
   `async` and `v` reads a result of it (an offset included, D62), or when they are transfers of
   one direction on one subchannel (D33). A hierarchy op without `async` makes each event inside
   it count as written without `async` for the events outside it.
2. No edge between a put and a get of a subchannel it feeds: in the async program the transfer is a
   rendezvous (D81), which needs both running.
3. Edges join the events themselves, inside hierarchy bodies too, never a whole hierarchy op (that
   is how a herd came to wait for the puts feeding its own gets, mlir-air #2551).
4. No edge from program order between two instances of one concurrent op (herd tiles; segment,
   launch and rank instances; parallel loop iterations), and none across an async hierarchy op:
   there only tokens order (D39).
5. When the other edges still order the two ends of a transfer, through a third op (a put, a copy
   over its source, then the get, `@ends_ordered_through_copy` in `formal/test/d81.mlir`), the
   line-by-line program is correct (the put hands its data over, D81) but the async one deadlocks
   without a buffer: the compiler must copy the source first, or reject the program.

`Derive.lean` computes these edges (`IProgram.deriveOrder`) and keeps the order, not every edge:
scanning back, a write by an op without `async`, in program order with every event `v` is, is
itself ordered after what touched its elements earlier, so the scan stops there for those
elements, except for the other ends of a transfer that write is; transfers of one subchannel and
direction form a chain. `IProgram.deriveOrder_reach_iff` (`DeriveProof.lean`) proves the reduced
edges reach exactly what every edge of the rule reaches. The instantiation does not apply it.

Not yet checked: that a compiled program gives the line-by-line program's result. `air-veir run`
computes both outcomes; comparing them over the corpus is the next step.

## D78. Phases of one herd (✅ 2026-12-10; revised 2026-12-28)

mlir-air treats herds of one name as time phases of one physical herd (`AIRMiscPasses.cpp`, herd tile
counting), and the Triton-XDNA Gemma4 fused prefill relies on it: its attention and GEMM herds are
split into prologue, body and epilogue herds of one name, and each core keeps state in an L1 buffer
allocated outside them.

D78: herds of one name and one shape are phases of one herd, the same tiles at different times. A
tile keeps its own L1 from one phase to the next, so per-core state carried across the phases is
written as a buffer outside them with the herd's sizes as leading dimensions, each core taking its
slice by tile index (D46 (ii); `@phases_partitioned` in `formal/test/d78.mlir`). A buffer every core
uses whole is one buffer the cores share, and they race on it (D47). Until 2026-12-28 the model gave
each core a copy of such a buffer when each copy was written before it was read (D72); that is
withdrawn.

## D81. Synchronous ops run line by line; a synchronous put completes on hand-over (✅ 2026-12-10)

An op written without `async` is a blocking event in program order again (D24, D35, D39, D45): it
waits for the blocking events before it, and the events after it wait for it. Async ops are ordered
only by tokens; a synchronous op does not wait for an earlier async op it has no token path from.

A synchronous put completes when its data is handed to the channel. Its elements are buffered
(`Elem.buffered`), so the put finishes without its get, and what it sends is its source as it was
then. A synchronous get completes when it has all its elements. From an async put, every transfer
is a rendezvous, whether its gets are written with `async` or not, and a broadcast element meets
every get at once (D29, D53). D30 and D51 buffered an element when either end was sync; D81 decides
by the put alone.

Elements of synchronous puts that no get takes stay in the channel at the end: an error
(`air-veir races`, D75). The hardware has no such buffer: the compiler runs the put's DMA alongside
the ops after it, and an op that overwrites the put's source waits until the DMA has read it. A
program where that waiting forms a cycle needs a real copy and is rejected by the compiler; that
check is not part of this model.

In VeIR's tests (`formal/test/d81.mlir`): a get written before its put deadlocks; a put, a copy over
its source and a get leave the get with the values handed over; a "write, then signal through a
channel" orders the write before the reader again (`ranks.mlir`).

## D82. Tokens are the only order between events (✅ 2026-12-10)

A channel moves data from a put to its gets. It orders nothing beyond its two ends: a get having
completed does not, by itself, order anything after the feeding put's reads. D36(b) said it did,
and that is withdrawn. Two events that touch a common element, one writing it, must be ordered by a
token path: the event graph, with the program order of synchronous ops (D81) and the start and end
of hierarchy instances. The two ends of one transfer are the exception: the channel orders them
element by element (D36(a)), and the channel model checks that.

`air-veir races` checks it after the channel model, per order of the puts (D52): each event's
footprint is what its labels touch, and `TokRace.tokRaceFreeB` compares the events that touch a
common buffer, with the reachability rows of the event graph. `tokRaceFree_of_tokRaceFreeB` proves
the check sound for `TokRaceFree`. A pair the channel model already reports is not reported again.

Example (`formal/test/d82.mlir`): a broadcast put reads an L2 buffer, a herd gets it, and the buffer is
deallocated after the herd. Waiting for the herd alone is a race under D82; the dealloc must also
hold the put's token.

Across instances of a concurrent op (herd tiles, segment, launch and rank instances) no token can
join two events, and D82 applies there too (decided 2026-12-10): writing shared memory and then
signalling another instance through a channel is a race (`ranks.mlir`, `@signalled_read`). Data
between instances travels in the channel itself: the producer puts its buffer, the consumer gets
into its own and reads that. Neighbouring AIE tiles that share L1 are an implementation of such a
transfer: the backend may place the consumer's buffer on the producer's and hand it over with locks
instead of a DMA, as mlir-aie's objectFifo does, provided the producer does not write that memory
again until the consumer is done with it. In the 182 captured `aircc` inputs no design signals
through a channel to order shared memory; the neighbour sharing they contain (`col_relay`) has no
synchronisation at all and is a race under D46 already.

`air-veir run` reports one outcome when the channel model proves it, and says when D82 still finds
pairs ordered only through a channel.

Not yet covered: the loop template (`LoopTemplate`, `LoopCert`), used when a function cannot be
instantiated, does not run this check.

## D80. Parallel loops may run their iterations in any order (✅ 2026-12-10)

`scf.parallel`, `scf.forall` and `affine.parallel` mean what upstream says: the iterations may run in
any order, overlapping or one at a time. D27 had them all run at once; only `air.herd` and
`air.segment` instances do (D37). Lowering a loop into a herd strengthens it to that.

VeIR instantiates the iterations overlapping, as before, and checks every order of running them one
at a time as programs of their own. Running a loop's iterations in the order `pos`, each iteration
waits for the blocking ops (`EventKind.blocking`) of the iterations placed before it:
`Chan.serialize p I pos` is `p` with those waits added to every event of the later iterations, the
same streams, and nothing else. A program is deadlock-free under D80 when every such program
completes.

**No deadlock** (`Chan.serialize_completes`). Build the iteration graph `Gss`: `A → A'` when `A`
has a blocking op and another iteration `B` of `A`'s loop, other than `A'`, has an event that a
blocking op of `A'` needs in every execution (`HB`). If `p` completes and `Gss` has no cycle, every
order completes. The proof: a cycle of waits in a serialized program needs an added wait; following
it, the waits between iterations form a cycle of steps `X before B, B needed by Y`, and steps whose
`B` is the next iteration fold into the one before (same loop, later position), leaving a cycle of
`Gss` (`gss_cycle`). Without cycles a potential orders the labels of `p`'s complete execution
(`potential_of_acyclic`), and firing them in that order is an execution of the serialized program
(`complete_of_potential`, through `en_transfer`: what enables a label in `p` enables it in a program
that only waits for more, once that has fired).

`air-veir races` decides it with a certificate: for each label of a checked complete execution, the
tracked events whose start it needs, as bits, closed along `hbPreds` (`ancOkB`), and ranks of the
iterations that every edge of `Gss` read from those bits increases (`gssOkB`). Both are computed by
untrusted code and checked; `d80_free` and, on chunked transfers, `d80_free_chunked` (serializing
and chunking commute: `chunked_serialize`) give the verdict.

**Deadlock** (`d80_deadlock`, `d80_deadlock_chunked`). When the ranks do not exist, `air-veir`
tries orders: one placing each step of a cycle of `Gss` before its witness, the iterations' own
order and its reverse, and checks each serialized program with `Chan.checkH`; a stuck one is a
proven deadlock, reported with its order. If none is, the verdict is "not covered".

Examples (`formal/test/d80.mlir`): a loop whose iteration 1 gets what iteration 0 puts deadlocks run
1 then 0; two loops in two tiles, each waiting on the other's second iteration, deadlock run 0 then
1 in both; a loop whose iterations only put to separate subchannels, or whose ops are async, does
not deadlock in any order.

Not covered: the loop template (`LoopTemplate`), used when a function cannot be instantiated.

## D83. A channel op's indices must name a subchannel (✅ 2026-12-12)

A put's indices lie within the channel's `size`; a get's within its `broadcast_shape`, or its
`size` when it has none (a broadcast put feeds the destinations of that shape, D29). An index
outside these names no subchannel. Such a program is not valid AIR, and `air-veir` refuses it with
the op, the dimension and the bound, rather than running it as a get that no put feeds (which the
channel model would report as a deadlock).

Found in `programming_examples/flash_attention/kernel_fusion_based` (`attn_npu1.py`, `attn_npu2.py`,
`attn_npu2_seqfirst.py`): each row `s` of the herd has its own channel `QK2L1_{s}` with
`size=[H, 1, 1]` and `broadcast_shape=[H, 1, NQ]`, and its cores get at `[seg_x, ty, tx]`. For
rows 1 to 3 the middle index is `ty` > 0, outside the broadcast shape. `air-to-aie` does not check a
get's index on a broadcast channel and connects the channel's one put to all its gets, so the
design runs on hardware; under D83 its gets should index `[seg_x, 0, tx]`. Test:
`formal/test/d83.mlir`.

## D84. A call touches only the elements it is passed (✅ 2026-12-13)

D22 takes an op the model does not interpret to read and write every memref operand's whole
buffer; D22b narrowed that to the operands' elements for linalg ops and `memref.copy`. D84 does
the same for `func.call`: its callee reaches memory only through the memrefs it is passed (an
access outside a memref's elements is undefined upstream), so the call reads and writes those
elements and no others, every one of them. A view whose positions are not known before running
stays its whole buffer.

Found in `programming_examples/flash_attention/kernel_fusion_based/attn_npu2_temporal_causal.py`:
its buffers are `per_core()`, each core passing its own slab (a `memref.subview` at its herd
coordinates) to external kernels. Under D22 every call touched the whole buffer, and VeIR reported
races between each core's calls and the other cores' sends of their slabs (310 at `--lk 512`,
372 in the corpus capture); under D84 there are none. Test: `formal/test/d84.mlir`.

## D85. A count of 0: as many transfers as issues run (✅ 2026-12-13)

`air-dma-to-channel` tags an L3 put that a core starts in a loop with `air.device_issue_count = N`,
the starts it can count (D58). A run-time trip count, or a condition around the start in a loop,
gives starts it cannot count, and count 0. The tagged op is then as many transfers as the
`air.channel.issue`s of its id that run in its launch instance, in order, each started by the next
issue, its token waiting for all of them (as D58). VeIR counts the issues in a first
instantiation and instantiates again with that count. Test: `formal/test/d85.mlir` (D58's input
with count 0 gives D58's outcome).


## D86. What a token guarantees, statically (✅ 2026-12-23)

`air-dependency-canonicalize` drops a dependency of an op when another dependency of the op already
waits for it. Before 2026-12-23 it decided this on one graph holding every region of every branch op
and every iteration of a loop at once, so a path through one region removed an edge the other regions
need (fixed by mlir-air #2700: `wait_all [%1, %if]` became `[%if, %if]`, wrong when the region taken does not wait for
`%1`), and an iteration argument was taken to wait for the loop's initial token in every iteration,
which by D26 it does only when each yield waits for the iteration argument. Decided: a dependency may
be dropped only when another dependency guarantees it in every execution, with the guarantee of each
token as in the table row: a branch op's token guarantees only what every region's yield does, and a
loop's carried token keeps its initial token's guarantee only through yields that wait for it. The
model and theorems are `formal/AirFormal/TokPrune.lean`. Pruning keeps every execution's order.

## D87. `air.refeed_count` on an L2 get (✅ 2026-12-25)

`air-opt-memtile-dma-bds` folds a loop of N gets whose offsets the induction variable does not
reach into one get. On a core (L1) it does not fold them (the core would take its lock once, not N
times); on a memtile (L2) it does, because the memtile's S2MM descriptor repeats for every round
that arrives. Read as written, the folded get takes one round and the other N-1 have no get: a
deadlock, where the hardware completes. Decided (option 1 of three, "reuse air.refeed_count"): the
fold records N as the get's own `air.refeed_count`, and an L2 get with a count N is N receives of its
pattern into the same place, in order, its token after the last, as the loop was.
- `getRefeedCount` does not read a get's own count, so the lowering is the same with or without it
  (`mlir/test/Conversion/AIRToAIE/memtile_get_rounds_count.mlir`).
- The channel declaration's count (D61) does not apply to gets, as before.
- A count on a get outside L2 is refused: nothing in the lowering would count those rounds.
- Nested folded loops multiply their counts on the get.
Tests: `formal/test/d87.mlir`; `unroll_repeated_get.mlir` (the fold keeps the count).

## D89. A host chain: one issue for every run (✅ 2026-12-29)

`air-dma-to-channel` (mlir-air#2853) makes an L2 transfer with a run-time length a host chain when it
is in a loop of its segment, or shares its channel with other transfers of the segment. The
memtile's channel runs its descriptors as one chain, and a descriptor cannot be written while the
chain runs. So the host writes the whole chain once per dispatch, each descriptor's length from its
transfer's issue, and starts it with a repeat count. In AIR, one `air.channel.issue` marked
`air.host_chain` stands before the loops, and the channel op is tagged `air.host_chain = i` instead of
`air.device_issue`. D54's "the k-th issue starts the k-th transfer" does not describe it, so:
1. The issue with `issue_id = i` and the ops tagged `air.host_chain = i` belong together. Every
   transfer of those ops in the issue's launch instance (each run of each op) takes the issue's
   `length` as its outermost extent, as D54 (3) says, and moves no element before the issue has run.
2. There is one such issue per id and launch instance.
3. `count`, when given, is the number of those transfers in the launch instance (the trip counts of
   the run-time loops around the op, multiplied); any other number is an error. The lowering
   repeats the chain's tasks from it.
4. An id is a host chain's or D54's: an issue marked `air.host_chain` with an op tagged
   `air.device_issue`, or the reverse, is an error.

The model checks `count` when it pairs the transfers with the issue, so the count must be known
before running (`--args`); otherwise the function is refused, and a loop template does not cover a
host chain yet. Test: `formal/test/d89.mlir`.

## D90. A counting token bound to a buffer (✅ 2026-12-29)

Cores of one herd that hand a buffer allocated outside the herd to each other (one writes it, the
next reads it, in turn) had no way to say so in AIR: tokens do not cross between the cores of a
herd, and a channel moves data, it does not order other accesses (D82). `air-to-aie` inferred
producer/consumer locks for such buffers from the cores' accesses. D90 states the hand-over in the
program, as the hardware does it (AIE locks, T1 in `AIE_SEMANTICS.md`):

```mlir
%buf   = memref.alloc() : memref<192xbf16, 2 : i32>
%full  = air.token.alloc %buf {init = 0} : memref<192xbf16, 2 : i32> -> !air.token
%empty = air.token.alloc %buf {init = 1} : memref<192xbf16, 2 : i32> -> !air.token
air.herd ... args(%b=%buf, %f=%full, %e=%empty) ... {
  // the writing core, each trip
  air.token.acquire %e
  func.call @produce(%b)
  air.token.release %f
  // the reading core, each trip
  air.token.acquire %f
  func.call @consume(%b, ...)
  air.token.release %e
}
```

1. `air.token.alloc %m {init = n}` is a counter bound to the buffer `%m`, starting at n. It is created
   outside the herds that use it and passed to them through `args`; every core sees the same counter.
2. `air.token.acquire %t {amount = v}` waits until the count is at least v, then subtracts v;
   `air.token.release %t {amount = v}` adds v. `amount` defaults to 1. Without a result each is
   blocking, in program order (D81); with one, it is async and its token fires once it is done.
3. A token's acquires are totally ordered by tokens (program order of synchronous ops included), and
   so are its releases; otherwise the program is an error, as two endpoints of one subchannel are
   (D33). The j-th acquire then waits for one release: the first after which the initial count plus
   the amounts released cover the amounts acquired up to and including the j-th.
4. Everything ordered before that release is ordered before everything ordered after the acquire,
   on every buffer, as a token path from the release to the acquire would order it (decided
   2026-12-29, "remove it, follow the hardware": an AIE core runs in program order, so what it did
   before releasing a lock is done before another core's acquire of that lock returns, T1, T4).
   `%m` decides where the token lives (point 6), not what it orders.
5. An acquire that the releases never cover waits forever, and so do acquires and releases that wait
   for each other in a cycle: the program deadlocks. The count left at the end is not constrained.
6. Device (D47's device part): `%m`'s tile and every core and DMA acquiring or releasing its tokens
   must be adjacent tiles of an npu1/npu2 device; otherwise the compiler reports an error. npu3 has
   no shared L1.

Several writers of one buffer and one reader: one pair of tokens per writer, and the reader taking
each writer's part on its own (for a DMA, one transfer per part, each between that writer's acquire
and release). One pair shared by the writers is refused by point 3, and rightly: a count does not
say who released it, so a writer that runs ahead takes a second turn and writes its part again
before the reader has read the first.

The model (`IProgram.withTokens`) pairs each acquire with its release after instantiation, adds the
wait as an edge (point 4), and numbers the events again in an order of the new graph (the channel
model needs every edge to point forward). Not yet: tokens in a loop template (refused); points 3 and
5 are reported as errors, not as proven verdicts. Test:
`formal/test/d90.mlir`.
