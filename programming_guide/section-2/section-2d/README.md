<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 2d - Dataflow between herds

A segment may contain several herds. When one herd produces data that another consumes, the data can move directly from the L1 memory of a producing core to the L1 memory of a consuming core over the stream interconnect, without passing through L2 or L3. In AIR this is a channel whose put is in one herd and whose get is in the other.

The design in [herd_to_herd.py](./herd_to_herd.py) computes `C = 2 * (A + 1)` as a two-stage pipeline. A `producer` herd of four cores computes `T = A + 1`, and a `consumer` herd of four cores computes `C = T + T`. Tile `i` of `T` travels from producer core `i` to consumer core `i`.

## Walkthrough of herd_to_herd.py

```python
chan_in = air.channel("ChanIn", size=[CORES])
chan_mid = air.channel("ChanMid", size=[CORES])
chan_out = air.channel("ChanOut", size=[CORES])
```

```python
with air.herd([range(CORES)], name="producer", shape=(CORES,)) as p:

    @p.body
    def _(tx):
        a = air.alloc([TILE], i32, scope=p.private())
        t = air.alloc([TILE], i32, scope=p.private())
        for _ in air.sequential(0, TRIPS):
            chan_in.get(a, indices=[tx])
            t[:] = a[:] + 1
            chan_mid.put(t, indices=[tx])

with air.herd([range(CORES)], name="consumer", shape=(CORES,)) as q:

    @q.body
    def _(tx):
        t = air.alloc([TILE], i32, scope=q.private())
        c = air.alloc([TILE], i32, scope=q.private())
        for _ in air.sequential(0, TRIPS):
            chan_mid.get(t, indices=[tx])
            c[:] = t[:] + t[:]
            chan_out.put(c, indices=[tx])
```

* `ChanMid` connects the two herds. Both endpoints are L1 buffers in different herds.
* Neither herd refers to a buffer of the other. In the emitted IR neither herd has an `args` list: everything a herd exchanges with the rest of the design goes through channels, which are referred to by name.
* The two herds are written one after the other, and that is what the program means: `producer` runs, then `consumer`. The order is valid because a put completes when its data is handed to the channel, without waiting for a receiver. Because no put waits, the compiler may run the two herds concurrently: on the hardware each get waits for the matching put and each put waits until the receiver has space, so producer and consumer advance together, at the rate of the slower stage. Written in the other order, the program would deadlock: `consumer`'s first get would wait for a put that runs only after `consumer` finishes. When the compiler double-buffers the L1 buffers of the two loops (Section 5), the producer can compute tile `k + 1` while tile `k` is in transit, so the stages may be up to one tile apart.

## The emitted IR

```mlir
air.channel @ChanIn [4]
air.channel @ChanMid [4]
air.channel @ChanOut [4]
...
air.segment @segment_0 ... {
    air.channel.put  @ChanIn[%1] (%arg8[%0] [2048] [1]) : (memref<8192xi32>)
  air.herd @producer  tile (%arg10, %arg11) in (%arg12=%c4, %arg13=%c1_1) {
      air.channel.get  @ChanIn[%0] (%alloc[] [] []) : (memref<512xi32, 2 : i32>)
      air.channel.put  @ChanMid[%1] (%alloc_4[] [] []) : (memref<512xi32, 2 : i32>)
  }
  air.herd @consumer  tile (%arg10, %arg11) in (%arg12=%c4_2, %arg13=%c1_3) {
      air.channel.get  @ChanMid[%0] (%alloc[] [] []) : (memref<512xi32, 2 : i32>)
      air.channel.put  @ChanOut[%1] (%alloc_4[] [] []) : (memref<512xi32, 2 : i32>)
  }
    air.channel.get  @ChanOut[%1] (%arg9[%0] [2048] [1]) : (memref<8192xi32>)
}
```

Each herd is placed on its own set of compute tiles. An L1-to-L1 channel becomes a stream route from the MM2S DMA channel of the producing tile to the S2MM DMA channel of the consuming tile.

## Cascade connections

Adjacent compute tiles are also connected by a **cascade** interface, which passes data from the accumulator registers of one core to the next without going through memory or a DMA. A channel declared with `channel_type="npu_cascade"` is lowered to it. Because a cascade is a physical link between neighbors, the herds or cores it connects must be placed adjacent to each other, which `air.herd(..., at=(column, row))` can enforce. [`cascade_reduction`](../../../programming_examples/cascade_reduction/) chains four cores with a cascade channel. [`herd_dataflow`](../../../programming_examples/herd_dataflow/) combines L1-to-L1 channels, a cascade and an external kernel in a three-herd pipeline.

## <u>Exercises</u>

1. Run `make run` and `make print`.

2. How many compute tiles does the design occupy, and how many cores read from or write to L3?
    <details><summary>Answer</summary>
    Eight compute tiles: four for each herd. Only the producer cores receive data from L3 (through <code>ChanIn</code>) and only the consumer cores send data to L3 (through <code>ChanOut</code>). <code>T</code> never leaves the array.
    </details>

3. Add a third herd that computes `D = C + 5` between `consumer` and the L3 output, using a new channel bundle. On npu1, what limits the number of such stages?
    <details><summary>Answer</summary>
    Each stage of four cores occupies four compute tiles. npu1 has 16 compute tiles (4 columns × 4 rows) and npu2 has 32 (8 × 4), so npu1 accommodates at most four such stages and npu2 eight, before routing and DMA-channel limits are considered.
    </details>

-----
[Prev](../section-2c/) &middot; [Top](../..) &middot; [Next](../../section-3/)
