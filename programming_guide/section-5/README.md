<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 5 - The compilation pipeline

The designs in the previous sections stated what to compute and which data to move, but not when operations execute, which DMA engine performs each transfer, or where each herd is placed. `aircc` derives these from the program. This section follows one design through the pipeline and shows the transformations that determine its schedule and its use of hardware resources.

The design in [pipeline.py](./pipeline.py) computes `C[i] = A[i] + B[i mod 512]`, the function of [Section 2c](../section-2/section-2c/), using only `air.ops.load` and `air.ops.store`. Every core loads the same `B` once, then loops over its part of `A` in 512-element tiles:

```python
with air.herd([range(CORES)], name="herd_0", shape=(CORES,)) as h:

    @h.body
    def _(tx):
        a = air.alloc([TILE], i32, scope=h.private())
        b = air.alloc([TILE], i32, scope=h.private())
        c = air.alloc([TILE], i32, scope=h.private())
        air.ops.load(b, B)
        for i in air.sequential(0, SPAN, TILE):
            base = tx * SPAN + i
            air.ops.load(a, A[base : base + TILE])
            c[:] = a[:] + b[:]
            air.ops.store(c, C[base : base + TILE])
```

The program contains no broadcast, no channels and no double buffering. The compiler introduces all three.

## Structure of the pipeline

`aircc` processes a module in five stages:

1. **AIR optimization**: passes on the AIR dialect. Dependency analysis, broadcast detection, DMA-to-channel conversion, channel fusion, L2 buffer splitting, ping-pong buffering, buffer descriptor optimization.
2. **Placement**: herds are assigned to rectangles of compute tiles (`air-place-herds`).
3. **Lowering to MLIR-AIE** (`air-to-aie`): one `aie.device` with tiles, buffers, locks, DMA programs, stream routes and core programs.
4. **Host program** (`air-to-std`, `airrt-to-npu`): the runtime sequence that configures the shim DMAs for each invocation.
5. **Back end** (MLIR-AIE's `aiecc`): core code generation with Peano, routing, and packaging into the xclbin or ELF.

`make debug-ir` runs the design with `debug_ir=True` (`aircc --debug-ir`), which saves the IR after every pass of stages 1 to 4 in `build/air_project/debug_ir/`, numbered in execution order, together with `pass.log`:

```
pass_000_initial_input.mlir
...
pass_007_after_air-dependency.mlir
pass_010_after_air-broadcast-detection.mlir
pass_011_after_air-specialize-dma-broadcast.mlir
pass_012_after_air-dma-to-channel.mlir
...
pass_038_after_air-ping-pong-transform.mlir
...
pass_046_after_air-place-herds.mlir
...
pass_051_after_air-to-aie.mlir
...
pass_064_after_airrt-to-npu.mlir
```

The numbering depends on the design and on the compiler version. Any file can be given to `air-opt` to rerun a pass in isolation. For example, the following reproduces the dependency analysis:

```bash
air-opt pass_006_after_scf-forall-to-parallel.mlir -air-dependency
```

## Dependency analysis: `air-dependency`

The pass makes every operation asynchronous and connects the operations with tokens according to the buffers they access:

```mlir
%2 = air.herd @herd_0 async tile (%arg13, %arg14) in (%arg15=%c4, %arg16=%c1_0) args(...) {
  %async_token, %results = air.execute -> (memref<512xi32, 2 : i32>) {
    %alloc = memref.alloc() : memref<512xi32, 2 : i32>
    air.execute_terminator %alloc : memref<512xi32, 2 : i32>
  }
  ...
  %3 = air.dma_memcpy_nd async [%async_token_1] (%results_2[] [] [], %arg18[] [] []) ...
  %4 = air.wait_all async [%async_token, %async_token_3, %3]
  %5 = scf.for %arg20 = %c0 to %c4096 step %c512 iter_args(%arg21 = %4) -> (!air.async.token) {
    %7 = air.dma_memcpy_nd async [%arg21] (%results[] [] [], %arg17[%6] [512] [1]) ...
```

* Each `air.dma_memcpy_nd` and region becomes `async` and returns a token. Its dependency list (`async [...]`) names the tokens it must wait for.
* Other operations, such as allocations and the vector computation, are wrapped in `air.execute` so that they produce tokens too.
* Loops carry a token through `iter_args`, which orders each iteration after the operations of the previous one that it depends on.
* A dependency is created where one operation writes memory that another reads or writes, and from the allocation of a buffer to its uses: the load of `B` waits for the allocation of `b` (`%async_token_1`). The load of `B` and the allocations of `a` and `c` are independent of each other, so `air.wait_all` joins them before the loop.

The resulting graph is the basis of all later scheduling. `air-opt ... -air-dependency -air-dependency-canonicalize -air-dependency-parse-graph="output-dir=dot"` writes it as Graphviz files, one per region. [AIR async concurrency](../../docs/AIRAsyncConcurrency.md) describes the analysis in detail.

## Broadcast detection: `air-broadcast-detection`

The pass determines, for each transfer in a herd, which cores access the same data. The load of `B` does not depend on the core's coordinates, so all four cores read the same 512 elements. The pass annotates the transfer with the set of cores that share it (`broadcast_pattern`), and `air-specialize-dma-broadcast` rewrites the annotation into a broadcast set:

```mlir
%3 = air.dma_memcpy_nd async [%async_token_1] (%results_2[] [] [], %arg18[] [] []) {broadcast_set = #set, id = 1 : i32} ...
```

`omit_auto_broadcast=True` (`make no-broadcast`) disables both passes.

## DMA-to-channel conversion: `air-dma-to-channel`

The pass replaces each `air.dma_memcpy_nd` that crosses a region boundary with a channel: the endpoint on the outer buffer moves to the outer region and the endpoint on the inner buffer stays in the inner one, the put on the side the data comes from and the get on the side it goes to. For the loads of `A` and `B` the put is in the outer region; for the store of `c` to `C` the put is in the herd and the get at segment scope. Broadcast sets become broadcast channels:

```mlir
air.channel @channel_0 [1, 1] {broadcast_shape = [4, 1]}
air.channel @channel_1 [4, 1]
air.channel @channel_2 [4, 1]
...
%5 = air.channel.put async  @channel_0[] (%arg8[] [] []) {broadcast_set = #set} : (memref<512xi32>)
...
%66 = air.channel.put async [%arg13]  @channel_1[%arg10, %arg11] (%arg7[%64] [512] [1]) : (memref<16384xi32>)
...
%72 = air.channel.get async [%async_token, %arg21]  @channel_1[%arg13, %arg14] (%results[] [] []) : (memref<512xi32, 2 : i32>)
```

These are the channels written by hand in Section 2c: one broadcast channel for `B`, and one bundle each for `A` and `C`, indexed by the core coordinates. The put of a per-core transfer executes in a loop nest at segment scope that reproduces the herd's iteration space. From this point on, every transfer is a channel operation. Without broadcast detection, `B` is transferred over a bundle of four channels.

## Ping-pong buffering: `air-ping-pong-transform`

In the loop over tiles of `A`, the core computes on `a` while the next tile could already be arriving. With a single buffer it cannot: the next transfer into `a` must wait until the computation has read it. `air-label-scf-for-to-ping-pong` identifies loops where this occurs, and `air-ping-pong-transform` unrolls each by two and allocates a second copy of the buffers involved:

* The loop step changes from 512 to 1024, and each iteration of the new loop processes two tiles, one in each copy.
* `a` and `c` are allocated twice; `b`, which is not written in the loop, once. Each core has five L1 buffers instead of three.
* The dependency tokens are rearranged so that the transfer into one copy overlaps the computation on the other.

The transformation is applied to a loop only if the herd's L1 buffers, together with the copies it would add, fit in the L1 capacity; otherwise the loop is left single-buffered. The check does not include the core's stack (Section 1, exercise 4). `omit_pingpong="all"` (`make no-pingpong`) disables the transformation; `"L1"` or `"L2"` disables it for one memory level.

## Placement: `air-place-herds`

The pass assigns each herd a position on the array, recorded as attributes:

```mlir
air.herd @herd_0 async  tile (%arg10, %arg11) in (%arg12=%c4_1, %arg13=%c1_2) attributes {id = 3 : i32, x_loc = 0 : i64, y_loc = 2 : i64}
```

The 4×1 herd occupies columns 0 to 3 of row 2, the first row of compute tiles. `air.herd(..., at=(column, row))` in `air.api` sets the position explicitly; Section 2d explains when this is necessary.

## Lowering to MLIR-AIE: `air-to-aie`

`air-to-aie` produces an `aie.device` containing the physical resources that implement the design. For this design:

| Operation | Count | Meaning |
|---|---|---|
| `aie.tile` | 4 | The compute tiles of the herd (shim tiles are allocated later, at `aie-place-tiles`) |
| `aie.core` | 4 | One program per compute tile: the herd body with the core's coordinates substituted |
| `aie.buffer` | 20 | L1 buffers: five per core after ping-pong buffering |
| `aie.lock` | 24 | Semaphores that synchronize each core with its DMA: two per buffer, or per pair of ping-pong buffers |
| `aie.mem` | 4 | The DMA program of each compute tile, a chain of buffer descriptors (`aie.dma_bd`) |
| `aie.flow` | 12 | Stream routes: four from `A`, four to `C`, and four for the broadcast of `B` |
| `aie.shim_dma_allocation` | 9 | Shim DMA channels: four for `A`, four for `C`, one for `B` |

Without broadcast detection, the design needs twelve shim DMA channel allocations instead of nine. Without ping-pong buffering, it has twelve L1 buffers instead of twenty. The number of shim DMA channels is a common limit on how far a design can be widened, and broadcast reduces it.

## Further tools

* `air-runner` simulates a design at the level of the AIR dialect, using a cost model of the target, and emits a Chrome trace of the predicted schedule. It is used to evaluate a design or a pass before compiling for hardware. See [AIR runner](../../docs/AIRRunner.md).
* [formal/](../../formal/) contains a formal model of AIR's asynchronous semantics in Lean, and `air-veir`, a checker that reports races and deadlocks in AIR programs and checks whether a rewrite of the dependency graph preserves ordering.
* The [GEMM case study](../../docs/GEMMCaseStudy.md) follows a matrix multiplication through the pipeline, including the transformations of the tiling and packing stages that this design does not need.

## <u>Exercises</u>

1. Run `make debug-ir` and open `pass_007_after_air-dependency.mlir`. Which operations does the `scf.for` over tiles of `A` wait for before its first iteration?
    <details><summary>Answer</summary>
    The token <code>%4</code>: an <code>air.wait_all</code> of the allocations of <code>a</code> and <code>c</code> and of the transfer of <code>B</code>.
    </details>

2. Run `make no-broadcast` and compare `pass_..._after_air-dma-to-channel.mlir` with the one from `make debug-ir`.
    <details><summary>Answer</summary>
    The broadcast channel <code>[1, 1] {broadcast_shape = [4, 1]}</code> is replaced by a bundle <code>[4, 1]</code>: <code>B</code> is sent to each core separately. The lowered design has twelve <code>aie.shim_dma_allocation</code> operations instead of nine.
    </details>

3. Run `make no-pingpong`. Which passes are missing from the listing, and how many `aie.buffer` operations does `air-to-aie` produce?
    <details><summary>Answer</summary>
    <code>air-label-scf-for-to-ping-pong</code> and <code>air-ping-pong-transform</code> do not run. There are twelve buffers, three per core.
    </details>

4. Time the design with `python3 pipeline.py --iters 20` with and without `--omit-pingpong all`. Explain the result using Section 4a.
    <details><summary>Answer</summary>
    The latencies are almost equal. The design moves about 130 KB, so its latency is dominated by the fixed invocation cost; and its computation, a vectorized add, is short compared with the transfers. Ping-pong buffering hides computation behind data movement, and here there is little computation to hide.
    </details>

-----
[Prev](../section-4/section-4c/) &middot; [Top](..) &middot; [Next](../section-6/)
