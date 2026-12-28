<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 4a - Measuring latency and vectorizing

The design in [timing.py](./timing.py) adds two `bf16` vectors, as in Section 3, with three parameters: the vector length (`--n`, default 4194304), the number of cores (`--cores`), and the vector width of the computation (`--vector`). It reports the latency of one invocation and the resulting L3 bandwidth: two inputs read and one output written, `3 × n × 2` bytes.

## Timing with XRTRunner

```python
runner = XRTRunner(
    target_device=launch.target,
    omit_while_true_loop=False,
    instance_name="vector_add",
    runtime_loop_tiling_sizes=[4, 4],
    n_perf_iters=args.iters,
)
rc = runner.run_test(module, inputs=[a, b], expected_outputs=[ref], rtol=1e-2, atol=1e-2)
print(runner.last_latency_us)
```

With `n_perf_iters > 0`, `XRTRunner` invokes the loaded design `n_warmup_iters` times (10 by default) without timing, then `n_perf_iters` times, and reports the mean wall-clock time of an invocation as `Latency (us)`. Each timed invocation starts the run and waits for its completion. Copying inputs to and outputs from the device is not included. The result check uses the outputs of the last invocation.

## Measurements

The following latencies were measured with `make sweep` and `--n`/`--cores` variations on one Krackan Point (npu2) system. Absolute values depend on the device, the memory configuration and the driver; the relations between them are what the exercises below examine.

| n | Cores | Computation | Latency (µs) | L3 bandwidth (GB/s) |
|---|---|---|---|---|
| 4096 | 1 | vector | 72 | 0.3 |
| 4194304 | 1 | vector | 823 | 31 |
| 4194304 | 2 | vector | 470 | 54 |
| 4194304 | 4 | vector | 382 | 66 |
| 4194304 | 8 | vector | 374 | 67 |
| 4194304 | 1 | scalar (`--vector 0`) | 28418 | 0.9 |
| 4194304 | 4 | scalar (`--vector 0`) | 7775 | 3.2 |

Three observations follow:

* **Invocation has a fixed cost.** The 4096-element design moves 24 KB and takes 72 µs, almost all of which is the cost of starting a run and waiting for it to complete. Designs whose runtime is comparable to this cost should be measured at sizes where it is amortized, or the cost should be subtracted.
* **The vectorized design becomes bandwidth-bound at four cores.** From one to two cores, latency nearly halves; from two to four it falls by a further fifth; beyond four it barely changes: the design reaches the bandwidth of the path between DDR and the array, and more cores only wait longer for data.
* **The scalar design is compute-bound.** It is about 35 times slower than the vectorized one on one core, and its latency scales inversely with the number of cores, because computation and not data movement determines its runtime.

## Vectorization of elementwise code

`air.api` emits an elementwise expression as a loop over vectors. The vector width is chosen per element type and target unless `air.alloc(..., vector=...)` specifies it; `vector=0` emits a scalar loop. For `bf16` on npu2 the inner loop of the herd body, printed by `python3 timing.py -p`, has this form:

```mlir
scf.for %arg16 = %c0 to %c2048 step %c32 {
  %6 = vector.transfer_read %alloc_3[%arg16], %cst {in_bounds = [true]} : memref<2048xbf16, 2 : i32>, vector<32xbf16>
  %7 = vector.transfer_read %alloc_4[%arg16], %cst {in_bounds = [true]} : memref<2048xbf16, 2 : i32>, vector<32xbf16>
  %8 = arith.addf %6, %7 : vector<32xbf16>
  vector.transfer_write %8, %alloc_5[%arg16] {in_bounds = [true]} : vector<32xbf16>, memref<2048xbf16, 2 : i32>
}
```

The `vector` dialect operations are lowered by MLIR-AIE to AIE vector intrinsics and compiled by Peano. Not every operation is available at every width and element type: the AIE vector units implement a fixed set of operations per type, and an operation without an implementation fails to legalize during compilation. For example, a vectorized `int32` multiplication does not compile for npu2. Operations that the code generator cannot express efficiently are written as external kernels (Section 4b).

## <u>Exercises</u>

1. Run `make run`, then `make sweep`. Compare your measurements with the table above.

2. Find the smallest `--n` at which the four-core design reaches half of its bandwidth at `n = 4194304`. What does this imply about the problem sizes for which offloading this operation to the NPU is worthwhile?
    <details><summary>Answer</summary>
    With a fixed cost of about 70 µs, half of the asymptotic bandwidth is reached when the data-dependent time equals the fixed cost: on the system above, at roughly 800K elements (about 5 MB of traffic; 35 GB/s at <code>--n 786432</code>). Smaller standalone invocations are dominated by the invocation cost, which is why larger designs merge many operators into one invocation.
    </details>

3. Run `python3 timing.py --cores 4 --vector 8` and `--vector 16`, and compare with the default. Inspect the IR with `-p`.
    <details><summary>Answer</summary>
    The loop step and the vector type change with the width. With 16 lanes the latency equals that of the default 32 lanes, because the design is bandwidth-bound. With 8 lanes it increases (603 µs instead of 382 µs on the system above): at that width the computation limits throughput.
    </details>

-----
[Prev](../) &middot; [Top](../..) &middot; [Next](../section-4b/)
