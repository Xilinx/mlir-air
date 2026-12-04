# GPT-OSS-20B 8-row verify: design notes

## Operand precision

Every matmul operand on the cores is bfp16 (8 values share an exponent, 7-bit
mantissas). One such limb is not enough for GPT-OSS: its activations have
outlier dimensions, and a group holding one loses the precision of the other
seven. Measured with float64 references over 24 layers on a 140-token prompt
plus 8 tokens:

| Variant | Largest per-layer rel error | Next-token argmax |
|---|---|---|
| every matmul input in one limb | 1.9e-1 | 7/8 |
| every matmul input in two limbs | 1.6e-4 | 8/8 |
| two limbs on the norm outputs only | 2.3e-1 | 6/8 |
| two-limb activations, attention q/K/P/V in one limb | 2.6e-1 | 6/8 |
| two limbs everywhere including attention | 3.6e-4 | 8/8 |
| the same with bf16 kernel outputs | 6e-2 | 7/8 |

So every operand is two limbs, x ~ hi + lo with lo the bfp16 of x - hi
(`model_b8.to_tiles2`; on the cores, lo comes from a matmul against -I), and
the dense and expert kernels write float32. The second limb costs the Q4_1
kernel 0.31 -> 0.35 us per block and the MXFP4 kernel nothing measurable (its
nibble decode dominates). The SwiGLU still runs in bf16 vector arithmetic.

The MXFP4 kernel puts each row's e8m0 scale into the bfp16 exponent of that
row in the weight tile, so the matmul applies the scale exactly. The cores'
own bf16 -> bfp16 conversion sometimes takes one exponent less than the host
encoder (a negative largest value at -128); the values are equivalent, so
device-made tiles are compared by value.

## The one-dispatch verify (`layers24.py`)

One `air.launch(repeat=24)`, one wave per layer; the LM head is a separate
program.

| Tiles | Role |
|---|---|
| (2..5, 2..5) | The array: QKV (Q4_1), O as per-column partials, then the turns of four experts (one per column) |
| (c, 2), (c, 3), c = 0, 1, 6, 7 | Attention, one KV head per core, pair c = KV heads 2c', 2c'+1 |
| (c, 4) | Each pair's pre core: q with bias and RoPE, the new K and V rows |
| (0, 5), (1, 5) | Residual cores: rows 0-3 and 4-7 of h in float32 across waves, both RMSNorms, the router logits |
| (6, 5) | Planner: x tiles in two limbs, top 4 of 32 per row, the union plan |
| (7, 5) | Controller: starts the dense and expert weight transfers itself, two turns ahead per column |
| memtiles 2..5 | Each column's weights in and results out |
| memtiles 1, 0, 6, 7 | Each column's per-turn ring (x in, h gathered and broadcast back) and its pair's KV stream |

Per wave: the residual cores normalize h and the planner tiles it; QKV runs
on the array and goes to the pre cores; the attention cores stream their
heads' cache blocks (the blocks holding P .. P + 7 take the new rows on the
core and are written back whole, so the attention never reads its own cache
write); the heads' outputs go to the array for O; the residual cores add O and
its bias, normalize again and compute the router logits; the planner makes
the plan; the controller streams each turn's experts while the array runs
gate/up, the clamped SwiGLU, h through the column's ring, and down scaled by
the rows' scores; the residual cores add the sum and write h out for the
taps. P and the block ranges are run-time scalars; expert weights are packed
once on the host so one turn is one transfer per shim channel.

## AIR limits met, and what the programs do instead

- A core channel with a one-off transfer and a loop of a run-time count does
  not lower: cores, memtiles and the controller are count-free state machines.
- Counted memtile transfer loops become repeat-count DMA tasks; with them the
  multi-wave ELF gets a reset device and no `main` kernel and never starts.
  The programs have none (check: no `repeat_count = [1-9]` in
  `aie.air.mlir`, and `main.pdi` exists).
- A stride-0 repeat on a memtile transfer is compiled away; a re-feed loop
  costs one buffer descriptor per pass (24 per channel).
- Two gets on one core channel into different buffers in one loop iteration
  deliver wrong data; slices of an L1 buffer cannot be passed to an external
  function, and putting a slice drops the lock release: whole buffers only.
- A buffer is released at the end of the block that took it, so data must be
  copied inside that block; nothing orders a buffer's rewrite after its
  earlier put has finished sending.
- Packet broadcast with several producers deadlocks; a memtile merges all its
  outbound packet flows into one chain grouped by flow.
- Row 2 to row 1 carries 32 flows: gathers go down a column on the cascade.
- Shim DMAs take four dimensions; a transfer whose offset folds to a constant
  is armed once by the host and hangs when started again.
- Fully unrolled constant-bound core loops overflow program memory.
- Each dispatch has a fixed cost (0.4 ms for a dense projection, 1.15 ms for a
  MoE layer); that is why the verify is one dispatch.
