<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 2 - Data movement

A compute tile operates on L1 memory: its own and, on AIE2 and AIE2P, that of adjacent tiles. Operands therefore have to be moved into L1 and every result out of it, and on the NPU this movement is performed by DMA engines in the shim tiles, mem tiles and compute tiles, connected by the stream interconnect. AIR describes data movement with two operations:

* **`air.dma_memcpy_nd`**: a transfer between two buffers, with an explicit access pattern on each side. In `air.api` it is written `air.ops.load` and `air.ops.store`.
* **`air.channel.put` / `air.channel.get`**: the two endpoints of a named stream. A put and its matching get may be in different regions, at different memory levels, and may transfer different amounts per operation.

Both are lowered to the same hardware: DMA buffer descriptors, locks that synchronize DMAs with cores, and stream routes. The compiler converts DMA transfers into channels itself ([Section 5](../section-5/)), so the two forms differ in what the program states explicitly, not in the hardware they use. A transfer that reads like a copy between two buffers is written as a DMA. A connection between regions, a broadcast, or a stream consumed in pieces is written as a channel.

The subsections build on each other:

* **[Section 2a - DMA transfers and access patterns](./section-2a/)**
    * Multi-dimensional windows, offsets, sizes and strides
    * Data layout transformations performed by the DMA engines
* **[Section 2b - Staging through L2](./section-2b/)**
    * L2 buffers in a segment; L3 → L2 → L1 and back
* **[Section 2c - Channels](./section-2c/)**
    * Put and get, stream semantics, channel bundles, broadcast
* **[Section 2d - Dataflow between herds](./section-2d/)**
    * L1-to-L1 channels between two herds in one segment; cascade connections

-----
[Prev](../section-1/) &middot; [Top](..) &middot; [Next](./section-2a/)
