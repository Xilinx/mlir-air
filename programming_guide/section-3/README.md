<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 3 - A complete design

This section combines the constructs of Sections 1 and 2 into a design that processes an input larger than the array's on-chip memory, and describes how the host compiles, loads and runs it. The design, [vector_add.py](./vector_add.py), adds two `bf16` vectors of 65536 elements. The tiling has three levels:

| Level | Construct | Tile | Count |
|---|---|---|---|
| L3 → L2 | launch iteration space | 8192 elements (`CHUNK`) | 8 iterations |
| L2 → L1 | herd logical grid | 2048 elements (`TILE`) | 4 cores |
| L1 | elementwise loop | one vector | 64 vectors of 32 lanes per core (npu2) |

## The launch iteration space

```python
with air.launch([range(0, N, CHUNK)], name="vector_add") as launch:

    @launch.body
    def _(lx):
        with air.segment(name="segment_0") as seg:

            @seg.body
            def _():
                chunk = slice(lx * CHUNK, (lx + 1) * CHUNK)
                a_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                b_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                c_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                air.ops.load(a_l2, A[chunk])
                air.ops.load(b_l2, B[chunk])

                with air.herd([range(0, CHUNK, TILE)], name="herd_0", shape=(CORES,)) as h:
                    ...

                air.ops.store(c_l2, C[chunk])
```

Like a herd, a launch takes a list of ranges as its iteration space, and its body receives the iteration index (`lx`, from 0 to 7). Each point of the space instantiates the segment once: the segment stages one 8192-element chunk of `A` and `B` in L2, the herd adds it in four 2048-element tiles, and the segment writes the sum back. The L2 buffers are refilled for each point, so the iteration space of the launch is where tiling of the L3 tensors belongs.

```mlir
air.launch (%arg3, %arg4) in (%arg5=%c8, %arg6=%c1) args(%arg7=%arg0, %arg8=%arg1, %arg9=%arg2) : ... {
  air.segment @segment_0  args(%arg10=%arg3, %arg11=%arg7, %arg12=%arg8, %arg13=%arg9)
      : index, memref<65536xbf16>, memref<65536xbf16>, memref<65536xbf16> {
    %alloc = memref.alloc() : memref<8192xbf16, 1 : i32>
    ...
    %0 = affine.apply #map()[%arg10]
    air.dma_memcpy_nd (%alloc[] [] [], %arg11[%0] [8192] [1]) : (memref<8192xbf16, 1 : i32>, memref<65536xbf16>)
```

The launch index is passed to the segment as an `index` operand, `%arg10`, and the L3 offset of the chunk is computed from it.

On the NPU, the eight launch iterations execute one after another on one instance of the segment's hardware: one set of four compute tiles and the associated mem tile and shim DMAs. The compiler produces a **runtime sequence**, the host-side program that configures the shim DMAs for each iteration in turn. It is recorded in `air_project/npu.air.mlir` as `aie.runtime_sequence`:

```mlir
aie.runtime_sequence @vector_add(%arg0: memref<65536xbf16>, %arg1: memref<65536xbf16>, %arg2: memref<65536xbf16>) {
  scf.for %arg3 = %c0 to %c8 step %c4 {
    %3 = aiex.dma_configure_task_for @air_channel_5 {
      aie.dma_bd(%arg2 : memref<65536xbf16> offset = %2 len = 32768 sizes = [32768] strides = [1])
      ...
```

The runtime sequence iterates over the launch space in steps of four: `runtime_loop_tiling_sizes=[4, 4]` lets the compiler merge the shim transfers of four consecutive iterations into one 32768-element buffer descriptor. Because the cores serve every iteration, their programs must loop indefinitely rather than terminate after one. The designs therefore pass `omit_while_true_loop=False`: `XRTRunner` defaults to `True`, while `XRTBackend` and `launch.compile()` use `False`.

## Host-side interfaces

[vector_add.py](./vector_add.py) runs the same design through three interfaces, selected with `--host`. They differ in how much of the compile-load-run sequence they perform implicitly.

### `launch.compile()`: a callable kernel (`--host kernel`)

```python
kernel = launch.compile(target=target, output_format=output_format)
a, b = inputs()
c = kernel(a, b)
```

`compile()` traces the design, compiles it, and returns a `CompiledKernel`. Calling it checks the shapes and element types of the inputs against the declared tensors, allocates the outputs, runs the design and returns the outputs with their declared shapes. This is the shortest form, and the one used in Sections 1 and 2.

### `XRTRunner`: compile, run and compare (`--host runner`)

```python
module = launch.build(target=target)
runner = XRTRunner(
    target_device=launch.target,
    omit_while_true_loop=False,
    output_format=output_format,
    instance_name="vector_add",
    runtime_loop_tiling_sizes=[4, 4],
)
return runner.run_test(module, inputs=[a, b], expected_outputs=[reference(a, b)], rtol=1e-2, atol=1e-2)
```

`launch.build()` returns the traced MLIR module. `XRTRunner.run_test` compiles it, runs it with the given inputs, and compares each output with the expected array within the given tolerances. It prints `PASS!` or a summary of the mismatches, and returns a process exit code. Its constructor exposes the compiler options as keyword arguments (`omit_pingpong`, `omit_auto_broadcast`, `debug_ir`, `trace_size`, ...), and `n_perf_iters` makes it time the design (Section 4a). Most designs in `programming_examples` use this interface.

### `XRTBackend`: compile, load and invoke separately (`--host backend`)

```python
backend = XRTBackend(target_device=launch.target, omit_while_true_loop=False, ...)
artifact = backend.compile(module)
invoke = backend.load(artifact)
results = invoke(a, b, c)
backend.unload()
```

`XRTBackend.compile` runs `aircc` and returns an `XRTCompileArtifact` that records the files it produced (`output_binary`, `insts`). `load` creates an XRT context for them and returns a function that takes one array per tensor, inputs followed by outputs, and returns all of them after the run. This is the interface to use when a design is compiled once and invoked many times, or when its artifacts are consumed by another program.

## Build artifacts

`aircc` writes its outputs to the working directory (the `build/` directory when run through the Makefile):

| File | Content |
|---|---|
| `air.mlir` | The AIR module given to `aircc` |
| `air.xclbin` | The array configuration and the compiled core programs, loaded by XRT |
| `air.insts.bin` | The runtime sequence, compiled into NPU instructions; executed once per invocation |
| `air.elf` | With `--output-format elf` (npu2 only): a single file replacing the two above |
| `air_project/` | Intermediate files: the IR after placement (`placed.air.mlir`), the MLIR-AIE module (`aie.air.mlir`), the module with the runtime sequence (`npu.air.mlir`), and per-core ELF files |

The xclbin and instruction file can be run by any XRT host program, in C++ or Python. The kernel name in the xclbin is `MLIR_AIE`; `instance_name` sets the name of the instance.

## Makefile targets

| Target | Action |
|---|---|
| `make run` | Compile and run with `launch.compile()` |
| `make run-runner` | Compile and run with `XRTRunner` |
| `make run-backend` | Compile, load and run with `XRTBackend` |
| `make print` | Print the AIR module |
| `make clean` | Remove `build/` |

`TARGET=npu1|npu2` overrides device detection.

## <u>Exercises</u>

1. Run `make run`, `make run-runner` and `make run-backend`. Inspect `build/air_project/npu.air.mlir` and locate the runtime sequence.

2. On npu2, run `python3 vector_add.py --host backend --output-format elf`. Which files does the compilation produce?
    <details><summary>Answer</summary>
    <code>air.elf</code> replaces <code>air.xclbin</code> and <code>air.insts.bin</code>: the array configuration, the core programs and the runtime sequence are packaged in one file.
    </details>

3. Set `omit_while_true_loop=True` in `run_runner` and run `make run-runner`. Explain the result.
    <details><summary>Answer</summary>
    The run does not complete: after about a minute XRT reports a timeout (<code>ERT_CMD_STATE_TIMEOUT</code>). Each core executes its program once and stops, so only the first launch iteration is computed; the runtime sequence then waits for transfers of later iterations that no core will serve.
    </details>

4. Change `CHUNK` to 16384. Which levels of the tiling change, and what is the new number of launch iterations and cores?
    <details><summary>Answer</summary>
    The launch has 4 iterations; the herd grid has <code>CHUNK / TILE = 8</code> points, so <code>CORES = 8</code> and the herd is 8×1. The L2 buffers double in size. On npu2 the herd occupies eight columns and the design passes. On npu1, which has four columns, <code>air-place-herds</code> cannot place an 8×1 herd and compilation fails. Omitting <code>shape=</code> lets <code>air.api</code> choose a physical herd that fits (4 cores on npu1) and strip-mine the grid onto it.
    </details>

-----
[Prev](../section-2/section-2d/) &middot; [Top](..) &middot; [Next](../section-4/)
