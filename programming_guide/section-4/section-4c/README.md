<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 4c - Hardware traces

Latency measured on the host (Section 4a) covers a whole invocation. To see what an individual core does during the invocation, every compute tile has a trace unit that records timestamped hardware events (instruction events, vector instructions, lock requests, stream port activity) and sends them as packets over the stream interconnect. AIR configures the trace units, routes their packets to a shim DMA, and appends the trace to an output buffer in host memory.

This section traces the design of [Section 4b](../section-4b/). The [Makefile](./Makefile) in this directory compiles and runs it with tracing enabled, then converts the trace into a viewable form.

## Recording a trace

```python
runner = XRTRunner(
    ...,
    trace_size=args.trace_size,     # bytes reserved for trace packets
    trace_offset=N * 2,             # bytes of the first output before the trace
)
```

With `trace_size > 0`, `aircc` inserts packet-switched routes from the trace units of the compute tiles and mem tiles to the shim tile of their column, configures each trace unit at the start of the invocation, and directs the trace packets to host memory at `trace_offset` bytes past the start of the design argument with index 2. In this design that argument is the output `C`, so `trace_offset` is the size of `C` in bytes. A compute tile whose southward routes are fully used is not traced. `XRTRunner` enlarges that output buffer by `trace_size` bytes, separates the trace from the output after the run, and writes the trace to `trace_data.txt` as one 32-bit word per line in hexadecimal. The output is checked as usual.

`trace_size` is divided evenly among the columns of the device, and each column's share must hold the events of the tiles traced in that column over the whole run. When it is too small, the recorded trace covers only the beginning of the run. 64 KB is sufficient for this design.

## Converting the trace

The trace packets are decoded with the trace utilities of MLIR-AIE, which need the compiled design to know which tile and which event each packet refers to:

```bash
python3 -m aie.utils.trace.parse --input trace_data.txt --mlir air_project/npu.air.mlir --output trace.json
python3 -m aie.utils.trace.get_trace_summary --input trace.json
```

`trace.json` is in the Chrome trace event format and can be opened in [Perfetto](https://ui.perfetto.dev) or `chrome://tracing`. It contains one process per traced tile and one track per event type. `get_trace_summary` measures the intervals between the `INSTR_EVENT_0` and `INSTR_EVENT_1` events that the kernel raises with `event0()` and `event1()`:

```
core_trace for tile2,1
Total number of full kernel invocations is 7
First/Min/Avg/Max cycles is 267/ 267/ 267.0/ 267
...
```

The summary counts only the invocations whose start and end events are both in the trace, which here is fewer than the eight calls each core makes.

## Interpreting the cycle count

One call processes 2048 elements, 128 iterations of the 16-element loop. The software-pipelined loop of Section 4b issues one iteration every two cycles, so the loop accounts for 256 of the 267 cycles; the remainder is the function prologue and epilogue and the pipeline fill. The kernel processes 7.7 elements per cycle.

The same measurement for the variants of Section 4b, on npu2:

| Kernel | Cycles per call | Cycles per iteration |
|---|---|---|
| `__restrict` and `AIE_LOOP_MIN_ITERATION_COUNT(8)` | 267 | 2.1 |
| without `AIE_LOOP_MIN_ITERATION_COUNT` | 1808 | 14.1 |
| without `__restrict` | 1798 | 14.0 |

At 2 cycles per iteration, four cores process the 65536 elements in about 2048 cycles each, a few microseconds at the core clock. `make profile` in Section 4b reports a latency of about 80 µs per invocation on the same system. The difference is the fixed invocation cost and the time spent moving data between L3 and the array, which does not appear in the cores' instruction events.

## <u>Exercises</u>

1. Run `make trace`. Open `build/trace.json` in Perfetto and locate the `INSTR_EVENT_0` and `INSTR_EVENT_1` events of one core. How do the intervals between consecutive kernel calls compare with the duration of a call?
    <details><summary>Answer</summary>
    On the system used for this guide, consecutive calls start 800 to 1400 cycles apart, while a call lasts 267 cycles. Each core is idle for most of the run, waiting for the next tile to arrive: the design is limited by data movement, as Section 4a found from the latency measurements.
    </details>

2. Remove `AIE_LOOP_MIN_ITERATION_COUNT(8)` from `section-4b/scaled_add.cc` and run `make clean trace`. Compare the cycle count with the table above.

3. Set `TRACE_SIZE=4096` and run `make clean trace`. What changes in the summary?
    <details><summary>Answer</summary>
    The trace buffer fills before any kernel call has both of its events recorded: the summary reports 0 complete invocations for every core.
    </details>

-----
[Prev](../section-4b/) &middot; [Top](../..) &middot; [Next](../../section-5/)
