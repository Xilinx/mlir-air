<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 2b - Staging through L2

The designs so far moved data directly between L3 and L1. Each such transfer occupies a shim DMA channel for its whole duration, and the shim tiles have few channels: a herd whose cores all read their operands from L3 quickly exhausts them. Mem tiles provide an intermediate level, L2, of 512 KB per mem tile, with DMA engines of their own. A design that stages data in L2 reads each operand from L3 once and distributes it to the cores from there.

The design in [l2_staging.py](./l2_staging.py) computes `C = A + 100` on four cores. It moves the whole of `A` into L2, has each core read its quarter from L2, collects the four results in L2 and writes them back to `C` with one transfer.

## Walkthrough of l2_staging.py

```python
with air.segment(name="segment_0") as seg:

    @seg.body
    def _():
        a_l2 = air.alloc([N], i32, scope=seg.private())
        c_l2 = air.alloc([N], i32, scope=seg.private())

        air.ops.load(a_l2, A)  # L3 -> L2

        with air.herd([range(0, N, TILE)], name="herd_0", shape=(CORES,)) as h:

            @h.body
            def _(tx):
                a = air.alloc([TILE], i32, scope=h.private())
                c = air.alloc([TILE], i32, scope=h.private())
                air.ops.load(a, a_l2[tx * TILE : (tx + 1) * TILE])  # L2 -> L1
                c[:] = a[:] + 100
                air.ops.store(c, c_l2[tx * TILE : (tx + 1) * TILE])  # L1 -> L2

        air.ops.store(c_l2, C)  # L2 -> L3
```

* **`seg.private()`** allocates in L2. A segment-scope buffer is shared by every herd in the segment and lives as long as the segment.
* **Transfers at segment scope** execute on the mem tile and shim DMAs, not on a core. The load of `a_l2` and the store of `c_l2` are issued once per segment instance.
* **Buffers cross region boundaries as operands.** The herd uses `a_l2` and `c_l2`, which were allocated outside it; `air.api` passes them in through the herd's `args`, because regions are isolated from above (Section 1).
* **L2 holds no computation.** A mem tile has no processor, so an elementwise expression on an L2 buffer is rejected. Only transfers may read or write L2.

## The emitted IR

```mlir
air.segment @segment_0  args(%arg8=%arg6, %arg9=%arg7) : memref<4096xi32>, memref<4096xi32> {
  %alloc = memref.alloc() : memref<4096xi32, 1 : i32>
  %alloc_1 = memref.alloc() : memref<4096xi32, 1 : i32>
  air.dma_memcpy_nd (%alloc[] [] [], %arg8[] [] []) : (memref<4096xi32, 1 : i32>, memref<4096xi32>)
  air.herd @herd_0  tile (%arg10, %arg11) in (%arg12=%c4, %arg13=%c1_2)
      args(%arg14=%alloc, %arg15=%alloc_1) : memref<4096xi32, 1 : i32>, memref<4096xi32, 1 : i32> {
    %alloc_3 = memref.alloc() : memref<1024xi32, 2 : i32>
    ...
    air.dma_memcpy_nd (%alloc_3[] [] [], %arg14[%0] [1024] [1]) : (memref<1024xi32, 2 : i32>, memref<4096xi32, 1 : i32>)
    ...
  }
  air.dma_memcpy_nd (%arg9[] [] [], %alloc_1[] [] []) : (memref<4096xi32>, memref<4096xi32, 1 : i32>)
}
```

The L2 buffers have memory space 1. The herd receives L2 buffers, not the L3 tensors, as arguments: its transfers are now L2 ↔ L1.

## Ordering

The program reads as a sequence: load `A`, run the herd, store `C`. The dependencies between these steps are not written in the program. The compiler derives them from the buffers each operation reads and writes ([Section 5](../../section-5/)). The herd's loads read `a_l2`, which the segment-level load writes, so they wait for it. The segment-level store reads `c_l2`, which the herd writes, so it waits for the herd. Operations with no such relation may execute concurrently.

## Capacity

L2 capacity is 512 KB per mem tile, with one mem tile per column. A buffer larger than one mem tile, or a set of buffers that does not fit in one, is distributed over several mem tiles by the compiler (`air-split-l2-memref`, Section 5). `air.api` rejects at trace time a set of L2 allocations that exceeds the L2 of the whole device.

## <u>Exercises</u>

1. Run `make run` and `make print`, and identify the transfers that execute on the shim DMAs and those that execute on the mem tile DMAs.
    <details><summary>Answer</summary>
    Transfers with an L3 memref on one side (memory space absent) use shim DMAs: the load of <code>a_l2</code> and the store from <code>c_l2</code>. Transfers between memory spaces 1 and 2 use the mem tile and compute tile DMAs.
    </details>

2. Replace `c[:] = a[:] + 100` with `c_l2[:] = a_l2[:] + 100` in the segment body, outside the herd. What happens?
    <details><summary>Answer</summary>
    Tracing fails: an elementwise read of an L2 buffer is rejected, because no processor can execute it.
    </details>

-----
[Prev](../section-2a/) &middot; [Top](../..) &middot; [Next](../section-2c/)
