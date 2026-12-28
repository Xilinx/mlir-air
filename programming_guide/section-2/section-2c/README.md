<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 2c - Channels

A DMA transfer names both of its endpoints, so it can only be written where both buffers are in scope. A **channel** separates the two endpoints. `air.channel` declares a module-level symbol; `put` sends data into it at one place in the program and `get` receives it at another, possibly in a different region and at a different memory level. The compiler pairs each put with its gets and allocates the DMA channels, buffer descriptors and stream routes that implement the connection.

The design in [channels.py](./channels.py) computes `C[i] = A[i] + B[i mod 512]` on four cores. It shows three properties of channels that a DMA transfer cannot state: stream semantics, channel bundles and broadcast.

## Walkthrough of channels.py

### Declarations

```python
chan_a = air.channel("ChanA", size=[CORES])
chan_b = air.channel("ChanB", size=[1], broadcast_shape=[CORES])
chan_c = air.channel("ChanC", size=[CORES])
```

```mlir
air.channel @ChanA [4]
air.channel @ChanB [1] {broadcast_shape = [4 : index]}
air.channel @ChanC [4]
```

* `size=[4]` declares a **bundle** of four independent channels, addressed by index. Each core of the herd uses the channel with its own index.
* `broadcast_shape=[4]` declares a single channel whose data is delivered to four receivers. One put is received by each of the four gets.

### Distribution over a bundle, and stream semantics

```python
# segment body
for i in air.parallel(0, CORES):
    chan_a.put(A[i * QUARTER : (i + 1) * QUARTER], indices=[i])

# herd body
for _ in air.sequential(0, QUARTER // TILE):
    chan_a.get(a, indices=[tx])
    ...
```

The segment puts one quarter of `A`, 2048 elements, into each channel of the bundle. Each core gets from its own channel in a loop, 512 elements per get. The sizes of a put and of the gets it feeds need not match: a channel is a stream, and each get receives the next 512 elements of the data that has been put. This is the main difference from `air.ops.load`, which requires both sides of a transfer to have the same shape.

The four puts are issued from `air.parallel`, which emits an `scf.forall` whose iterations are unordered. Two properties depend on this:

* The loop index selects a channel of the bundle. The compiler requires a bundle index to denote a spatial position, and rejects an index derived from a sequential (`scf.for`) loop.
* The iterations share one set of buffer descriptors. A Python `for` loop would instead unroll into four independent transfers at trace time, each needing its own DMA resources.

### Broadcast

```python
chan_b.put(B)                     # segment body: one put
chan_b.get(b, indices=[tx])       # herd body: one get per core
```

`B` is read from L3 once. The stream interconnect replicates it to the four cores, and each core's get names its own destination with `indices=[tx]`.

### Where puts and gets may appear

A put or get on an L3 tensor must be inside an `air.launch`, because it needs a shim DMA channel, which the compiler allocates only within a launch. It may be written at launch scope, in a segment body, or in a herd body that is enclosed by a segment. A put or get on an L1 buffer is written in the herd body.

Unlike DMA operands, channels are not passed through the region's `args`: they are module-level symbols, and both sides refer to them by name.

## The emitted IR

```mlir
scf.forall (%arg13) in (4) {
  air.channel.put  @ChanA[%1] (%arg10[%0] [2048] [1]) : (memref<8192xi32>)
}
air.channel.put  @ChanB[] (%arg11[] [] []) : (memref<512xi32>)
air.herd @herd_0 ... {
  air.channel.get  @ChanB[%0] (%alloc_2[] [] []) : (memref<512xi32, 2 : i32>)
  scf.for %arg17 = %c0 to %c4_4 step %c1_5 {
    air.channel.get  @ChanA[%1] (%alloc[] [] []) : (memref<512xi32, 2 : i32>)
    ...
    air.channel.put  @ChanC[%2] (%alloc_3[] [] []) : (memref<512xi32, 2 : i32>)
  }
}
scf.forall (%arg13) in (4) {
  air.channel.get  @ChanC[%1] (%arg12[%0] [2048] [1]) : (memref<8192xi32>)
}
```

Each put and get carries an access pattern on its local buffer, in the same `[offsets] [sizes] [strides]` form as `air.dma_memcpy_nd`. Data layout transformations (Section 2a) are therefore available on either side of a channel.

## Channels and DMA transfers

[Section 5](../../section-5/) compiles a design that computes the same function with `air.ops.load` and `air.ops.store` only. The compiler detects that every core loads the same `B` and converts the transfers into channels. The result has the same structure as the channels declared by hand here: a broadcast channel for `B`, and one channel per core for `A` and `C`. Writing channels explicitly is useful when the structure the compiler would infer is not the one intended, when data has to cross between herds (Section 2d), and when one put feeds a sequence of gets.

## <u>Exercises</u>

1. Run `make run` and `make print`.

2. Change the herd loop so that each get receives 1024 elements: `TILE = 1024`. Which other lines must change, and why does the L3 side not change?
    <details><summary>Answer</summary>
    Only <code>TILE</code> needs to change: the loop trip count is <code>QUARTER // TILE</code>, and the L1 buffers and the broadcast tensor <code>B</code> are sized by <code>TILE</code>. The puts at L3 still send 2048 elements per channel; the stream is now consumed in two gets instead of four.
    </details>

3. Replace `air.parallel` with a Python `range` in the loop that puts `A`. Print the IR and compare.
    <details><summary>Answer</summary>
    The <code>scf.forall</code> disappears and four separate <code>air.channel.put</code> operations with constant indices appear. The design still computes the same result, but the puts no longer share one set of buffer descriptors.
    </details>

-----
[Prev](../section-2b/) &middot; [Top](../..) &middot; [Next](../section-2d/)
