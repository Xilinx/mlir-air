<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 2a - DMA transfers and access patterns

An `air.dma_memcpy_nd` describes each of its two sides with three lists: offsets, sizes and strides, one entry per dimension, in elements. The DMA engine reads the source in the order this pattern defines and writes the destination in the order its own pattern defines. A data layout transformation therefore requires no computation: it is a pair of access patterns that visit the same elements in different orders.

The design in [transpose.py](./transpose.py) uses this to transpose a 64×64 `int32` matrix on a 2×2 herd. No core executes an instruction on the data.

## Walkthrough of transpose.py

```python
with air.herd([range(0, M, T), range(0, M, T)], name="herd_0", shape=(2, 2)) as h:

    @h.body
    def _(tx, ty):
        t = air.alloc([T, T], i32, scope=h.private())
        air.ops.load(t, A[tx * T : (tx + 1) * T, ty * T : (ty + 1) * T])
        air.ops.store(
            t.transpose(1, 0),
            B[ty * T : (ty + 1) * T, tx * T : (tx + 1) * T],
        )
```

The logical grid has two dimensions, so the body takes two tile indices. The core at `(tx, ty)` handles one 32×32 block.

**The load** reads a two-dimensional window of `A`: rows `tx*32` to `tx*32+31`, columns `ty*32` to `ty*32+31`. Indexing a tensor or buffer with slices names a region; it does not copy. The region becomes the source pattern of the transfer:

```mlir
air.dma_memcpy_nd (%alloc[] [] [], %arg14[%0, %1] [32, 32] [64, 1])
    : (memref<32x32xi32, 2 : i32>, memref<64x64xi32>)
```

The source pattern is offsets `[%0, %1] = [tx*32, ty*32]`, sizes `[32, 32]` and strides `[64, 1]`: 32 rows of 32 contiguous elements, separated by the row length of `A`. The destination, written as empty lists, is the whole L1 buffer in its natural order. The two sides must describe the same shape (unit dimensions aside), or, when either side is a view, the same number of elements; `air.ops.load` raises otherwise.

**The store** writes the block to the mirrored position of `B`, but reads it through a view. `t.transpose(1, 0)` describes the same buffer with its axes exchanged, which changes the pattern rather than the data:

```mlir
air.dma_memcpy_nd (%arg15[%2, %3] [32, 32] [64, 1], %alloc[0, 0] [32, 32] [1, 32])
    : (memref<64x64xi32>, memref<32x32xi32, 2 : i32>)
```

The source strides are now `[1, 32]`: the outer dimension advances one element, the inner one a full row. The DMA engine reads the L1 block column by column and writes the result row by row into `B`, which transposes it.

Two views are available on any buffer or tensor region:

* `.transpose(*perm)` permutes dimensions.
* `.reshape(*shape)` re-describes a contiguous region with a different shape.

Combined, they express the blocked layouts that the AIE matrix-multiply instructions consume, for example `.reshape(tm // 4, 4, tk // 8, 8).transpose(2, 0, 1, 3)` on a `[tm, tk]` region. [`matrix_multiplication/bf16`](../../../programming_examples/matrix_multiplication/bf16/) packs its operands this way. Both views raise instead of copying when a region cannot be re-described without moving data.

## Hardware constraints on access patterns

An access pattern is lowered to one or more buffer descriptors (BDs) of the DMA engine that executes it, and the patterns are constrained by what a BD can express:

* **Element width.** DMA engines address memory in 32-bit words. For element types narrower than 32 bits the innermost stride must be 1, so the transpose above cannot be expressed for `bf16`. [`data_transfer_transpose/dma_bf16`](../../../programming_examples/data_transfer_transpose/dma_bf16/) performs the same transpose with a kernel for that reason.
* **Dimensions and ranges.** The number of dimensions, and the ranges of sizes and strides, differ between shim, mem tile and compute tile DMAs. The compiler canonicalizes patterns to fit them (for example, by folding dimensions that are contiguous in memory) and reports an error when a pattern cannot be represented.
* **BD count.** Each tile has a fixed number of BDs and DMA channels. A design that issues many distinct transfers from one tile can exhaust them; [Section 5](../../section-5/) shows the passes that merge and reuse BDs.

## <u>Exercises</u>

1. Run `make run`, then `make print`. Locate the two `air.dma_memcpy_nd` operations and verify the source and destination patterns against the slices in `transpose.py`.

2. Replace `t.transpose(1, 0)` with `t` and change the reference check to `np.array_equal(b, a)`. Does the design pass? What does it compute?
    <details><summary>Answer</summary>
    It does not pass. Each block is copied without transposition to the mirrored block position, so <code>b</code> holds the four blocks of <code>a</code> with the two off-diagonal blocks exchanged, each block in its original orientation.
    </details>

3. The design uses a 2×2 herd. Change `shape=(2, 2)` to `shape=(2, 1)`, print the IR and run the design. How are the four blocks handled?
    <details><summary>Answer</summary>
    The herd is 2×1, and its body is enclosed in an <code>scf.for</code> loop of two iterations: the second dimension of the logical grid is strip-mined onto the cores. Each core transposes two blocks in sequence, and the DMA offsets are computed from the core coordinate and the loop index.
    </details>

-----
[Prev](../) &middot; [Top](../..) &middot; [Next](../section-2b/)
