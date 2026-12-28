<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# MLIR-AIR Programming Guide

This guide introduces programming AMD Ryzen™ AI NPUs with MLIR-AIR. It covers the AIR programming model, the `air.api` Python interface used to express designs in it, and the compiler that maps those designs onto the AI Engine array. Each section is built around a small design that runs on the NPU and that the reader is expected to modify.

The guide assumes familiarity with Python, NumPy and loop-level program transformations (tiling, strip-mining, double buffering). Familiarity with MLIR is helpful for the sections that read compiler output, but is not required to write designs.

> [Section 0](./section-0/) lists the software and hardware requirements and links the installation instructions.

-----

## The programming model in brief

* The NPU is a two-dimensional array of tiles. **Compute tiles** each contain a VLIW vector processor and 64 KB of local data memory (L1). **Mem tiles** each provide 512 KB of shared scratchpad (L2). **Shim tiles** connect the array to host memory (L3, DDR). Every tile has DMA engines; tiles exchange data over a configurable stream interconnect.
* An AIR design describes computation as a hierarchy of nested regions:
    * **`air.herd`**: a rectangular group of compute tiles that execute the same body; each core has its own coordinates in the herd. It is analogous to a thread block whose threads are physical cores.
    * **`air.segment`**: a group of herds together with the L2 memory they share. It is the unit of resource allocation on the array.
    * **`air.launch`**: an iteration space of segment instances, dispatched from the host.
* Memory is explicit. A buffer is allocated at a specific level (L1 in a herd, L2 in a segment); L3 tensors are the arguments of the design. Data moves between levels only through explicit operations: DMA transfers (`air.dma_memcpy_nd`) or channels (`air.channel.put` / `air.channel.get`).
* Designs are written as sequential programs. The compiler derives the dependencies between operations, represents them as asynchronous tokens, and uses the resulting graph to overlap data movement with computation and to map transfers onto DMA engines and stream connections.

A design written with `air.api`, the Python interface used throughout this guide:

```python
from air import api as air
from air.api import i32
import numpy as np

N, TILE = 4096, 1024

A = air.tensor([N], i32)                      # L3: design arguments
C = air.tensor([N], i32)

with air.launch(name="add_one") as launch:

    @launch.body
    def _():
        with air.segment(name="segment_0") as seg:

            @seg.body
            def _():
                with air.herd([range(0, N, TILE)], name="herd_0", shape=(4,)) as h:

                    @h.body
                    def _(tx):                     # tx: tile index
                        a = air.alloc([TILE], i32, scope=h.private())   # L1
                        c = air.alloc([TILE], i32, scope=h.private())
                        air.ops.load(a, A[tx * TILE : (tx + 1) * TILE])  # L3 -> L1
                        c[:] = a[:] + 1
                        air.ops.store(c, C[tx * TILE : (tx + 1) * TILE]) # L1 -> L3

kernel = launch.compile()                     # aircc -> xclbin + instruction stream
c = kernel(np.arange(N, dtype=np.int32))      # runs on the NPU
```

The functions registered as region bodies are executed once on the host, at trace time, and not on the device: running the Python program emits an MLIR module in the AIR dialect (`launch.mlir()` returns it as text). `launch.compile()` passes that module to `aircc`, which lowers it through MLIR-AIE and the Peano compiler to an `xclbin` and an NPU instruction stream, and returns a callable that runs the design through XRT.

## Where to go next

| Goal | Read |
|---|---|
| Install the toolchain and run a first design | [Section 0](./section-0/) |
| The full guide, in order | [Section 1](./section-1/) onward |
| The hierarchy and the tracing model | [Section 1](./section-1/) |
| DMA access patterns, L2 staging, channels, herd-to-herd dataflow | [Section 2](./section-2/) |
| A complete design and the three host-side interfaces | [Section 3](./section-3/) |
| Timing, vectorization, external C++ kernels, hardware traces | [Section 4](./section-4/) |
| What `aircc` does to a design, pass by pass | [Section 5](./section-5/) |
| Worked designs, from elementwise operators to LLMs | [Section 6](./section-6/) |
| The formal semantics of the AIR dialect | [AIR compute model](../docs/AIRComputeModel.md) |
| One GEMM taken through the whole pass pipeline | [GEMM case study](../docs/GEMMCaseStudy.md) |
| Op and pass reference | [MLIR reference](../docs/mlir_reference.md) |

## Sections

* [Section 0 - Getting set up](./section-0/)
* [Section 1 - The AIR hierarchy](./section-1/) (`air.launch`, `air.segment`, `air.herd`, tensors, allocation, tracing)
* [Section 2 - Data movement](./section-2/)
    * [2a - DMA transfers and access patterns](./section-2/section-2a/)
    * [2b - Staging through L2](./section-2/section-2b/)
    * [2c - Channels](./section-2/section-2c/)
    * [2d - Dataflow between herds](./section-2/section-2d/)
* [Section 3 - A complete design](./section-3/) (launch iteration space, host interfaces, build artifacts)
* [Section 4 - Performance](./section-4/)
    * [4a - Measuring latency and vectorizing](./section-4/section-4a/)
    * [4b - External C++ kernels](./section-4/section-4b/)
    * [4c - Hardware traces](./section-4/section-4c/)
* [Section 5 - The compilation pipeline](./section-5/) (dependency analysis, broadcast detection, DMA-to-channel conversion, ping-pong buffering, placement, lowering to AIE)
* [Section 6 - Example designs](./section-6/)

Every design in the guide runs from its directory with `make run` (and `make print` for the AIR IR), and is tested by `ninja check-programming-guide-peano` in the build tree.

## Glossary

### Hardware

| Term | Definition |
|---|---|
| **NPU** | The AI Engine array in AMD Ryzen™ AI processors. |
| **Compute tile** | An array tile containing an AI Engine processor (VLIW, SIMD vector units) and 64 KB of local data memory, which is L1 in AIR. Also *core*. |
| **Mem tile** | An array tile containing 512 KB of memory (L2 in AIR) and DMA engines, without a processor. |
| **Shim tile** | A tile in the bottom row that connects the array to host memory through its DMA engines (*shim DMA*). |
| **DMA channel** | One direction of a tile's DMA engine: MM2S reads memory onto a stream, S2MM writes a stream into memory. Each tile has a small fixed number. |
| **Buffer descriptor (BD)** | The hardware description of one DMA transfer: buffer, offset, length, and a multi-dimensional access pattern. Each tile has a fixed BD pool. |
| **Stream switch** | The per-tile interconnect that routes data between DMA channels, cores and neighboring tiles, circuit-switched or packet-switched. |
| **Cascade** | A direct accumulator connection between horizontally or vertically adjacent compute tiles. |

### Devices

| Term | Definition |
|---|---|
| **npu1** | Ryzen™ AI Phoenix and Hawk Point (XDNA, AIE2). AIR uses a 4 column × 4 compute-row array. |
| **npu2** | Ryzen™ AI Strix, Strix Halo and Krackan Point (XDNA 2, AIE2P). 8 columns × 4 compute rows. |
| **`npuN_Mcol`** | A device restricted to the first M columns of the array, e.g. `npu2_4col`. |

### AIR dialect

| Term | Definition |
|---|---|
| **`air.launch`** | The outermost region: an iteration space whose points each instantiate the enclosed segments. Dispatched from the host. |
| **`air.segment`** | A region that owns a set of herds and the L2 memory they share. |
| **`air.herd`** | A region executed by a rectangular group of compute tiles; the body is parameterized by the core's coordinates in the herd. |
| **Memory space** | The memref memory space encodes the level: none (or 0) for L3, 1 for L2, 2 for L1. |
| **`air.dma_memcpy_nd`** | A transfer between two memrefs, each side described by offsets, sizes and strides. |
| **`air.channel`** | A module-level symbol naming a point-to-point (or broadcast) connection; data enters with `air.channel.put` and leaves with `air.channel.get`. A channel can be declared as an array (*bundle*) of independent channels. |
| **Async token** | An SSA value of type `!air.async.token` that orders asynchronous operations. Produced by the compiler's dependency analysis, or written explicitly. |
| **`air.execute`** | Wraps a non-AIR operation (an allocation, a computation) so that it takes part in the token graph. |
| **`air.wait_all`** | Joins tokens. |

### `air.api`

| Term | Definition |
|---|---|
| **`air.tensor`** | Declares an L3 array; becomes a design argument. Inputs are passed before outputs. |
| **`air.alloc(..., scope=...)`** | Allocates a buffer: `h.private()` for L1 in a herd, `seg.private()` for L2 in a segment. |
| **`air.ops.load` / `air.ops.store`** | DMA transfers into / out of a buffer. A slice of the source or destination names the transferred region. |
| **`air.sequential`** | A loop whose trips execute in order (`scf.for`). |
| **`air.parallel`** | A loop whose trips are unordered (`scf.forall`); used for spatial fan-out such as one put per channel of a bundle. |
| **`air.extern`** | Declares a function in a separately compiled object file so that a herd body can call it. |
| **`air.symbol`** | A named compile-time integer, recorded in `launch.search_space`. |
| **Logical grid / physical herd** | The herd's iteration space (`[range(0, N, TILE)]`) and the number of cores that execute it (`shape=`). A logical grid larger than the physical herd is strip-mined onto it. |

### Compilation

| Term | Definition |
|---|---|
| **`aircc`** | The AIR compiler driver. It runs the AIR pass pipeline, lowers to MLIR-AIE, compiles each core with Peano, and packages the result. |
| **`air-opt`** | The pass driver, for running individual AIR passes on IR. |
| **Peano** | The open-source LLVM backend for AI Engine processors ([`llvm-aie`](https://github.com/Xilinx/llvm-aie)). Compiles core code and external kernels. |
| **xclbin** | The container XRT loads to configure the array. |
| **Instruction stream** | The host-to-NPU control sequence (`air.insts.bin`) that configures the shim DMAs for one invocation. |
| **ELF output** | On npu2, a single ELF file replacing the xclbin and instruction stream (`output_format="elf"`). |
| **XRT** | The [Xilinx Runtime](https://github.com/Xilinx/XRT), the host runtime that loads and runs NPU binaries. |
| **MLIR-AIE** | The [lower-level dialect and toolchain](https://github.com/Xilinx/mlir-aie) for AI Engine arrays that AIR lowers into. |

-----

## Further reading

* E. Wang et al. "From Loop Nests to Silicon: Mapping AI Workloads onto AMD NPUs with MLIR-AIR." *ACM Transactions on Reconfigurable Technology and Systems*, 19(2), 2026. [doi:10.1145/3785670](https://doi.org/10.1145/3785670) (the AIR paper).
* [AIR compute model](../docs/AIRComputeModel.md): the semantics of the hierarchy, memory, channels and tokens.
* [Asynchronous concurrency in AIR](../docs/AIRAsyncConcurrency.md): the dependency analysis passes.
* [GEMM case study](../docs/GEMMCaseStudy.md): a matrix multiplication through every pipeline stage.
* [The IRON programming guide](https://github.com/Xilinx/mlir-aie/tree/main/programming_guide) in MLIR-AIE: the level AIR lowers to.
* A. Rico et al. "[AMD XDNA™ NPU in Ryzen™ AI Processors](https://ieeexplore.ieee.org/document/10592049)." *IEEE Micro*, 44(6), 2024.
* AI Engine architecture manuals: [AIE-ML (AM020)](https://docs.amd.com/r/en-US/am020-versal-aie-ml/Overview); [AIE API user guide](https://xilinx.github.io/aie_api/topics.html) for kernel code.

-----
[Section 0 - Getting set up →](./section-0/)
