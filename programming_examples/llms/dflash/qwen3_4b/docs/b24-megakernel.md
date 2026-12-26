# Qwen3-4B B24 decode megakernel

`make compile BLOCK_SIZE=24` builds target and drafter programs for one anchor
and twenty-three proposals. B24 is an execution configuration: the drafter
checkpoints are trained at block size 16, and B24 does not imply a checkpoint
trained for twenty-four positions. It uses the same pinned models, Q4NX
packing, NPU prefill and host loop as B8 and B16. Context preparation handles
a twenty-four-row update in three dispatches.

## Mapping and ownership

| Path | B16 | B24 |
|---|---|---|
| Projection inputs | BF16 rows | `bfp16ebs8` blocks, 72 bytes per 8x8 tile |
| Projection schedule | Two token groups × two output subtiles (`2x2`) | Three token groups × one output subtile (`3x1`) |
| Residual and normalization | Two eight-row owners plus two caches | Three eight-row owners in a cascade chain, no caches |
| RoPE | One core | A Q core and a K/V core |
| GLU output | Sixteen-row slices | Each slice as three eight-row groups, encoded as the down projection's blocks |
| Attention | Two waves through the eight shards | Three waves; each shard sends its rows as blocks |
| Final valid C4096 prefix | 4080 | 4072 |

Every producer of a projection input writes `bfp16ebs8` blocks with
`ops.encode_bfp16`, and the projection contracts them directly
(`proj_ops.contract`). The blocks are the BFP16 operand the matrix product
would have converted the BF16 rows into, so the products are unchanged; a tile
moves in 72 bytes instead of 128, and the projection cores no longer convert
it. Producers write blocks group-major; the projection reads them
k-step-major (`_XFEED_BD` in `target_config.py`).

`b16_owners.py` also holds the B24 owners. Each owner normalizes its eight rows
per 128-wide part with `owner_ops.owner_norm_tiles`, which leaves them in the
8x8 tile order `encode_bfp16` reads, and encodes them. Owners 0 and 1 pass
their blocks down the cascade; owner 2 sends all three groups to the activation
MemTile. Owner 1 normalizes its own part before it forwards owner 0's: the
cascade sends wait for owner 2, which normalizes its own part meanwhile. A
cascade receive is not ordered after a pending send of the same buffer, so the
forwarded blocks land in a separate `staged` buffer and reach the send buffer
by a core copy.

RoPE splits by output: `rope_core.rope_compute(parts="q" | "kv")`. Every head's
q/k norm is its own, so each part equals the whole computation's result. The
K/V core finishes the block's KV append, which the KV readback waits for, while
the Q core supplies queries.

The attention shards are B16's, run for a third wave. Once a wave's rows are
joined in the first core's output buffer, that core encodes them into blocks in
the bytes of its dead second accumulator (`Buffer.view_as`) and sends 128
blocks per shard. The O projection gathers the four shards' blocks in bytes.
Relay, owner, RoPE and GLU placements are in `B24_FP` (`target_config.py`).

## Build, tests and timing

Use `BLOCK_SIZE=24` consistently with `compile`, `run`, `chat`, `verify`,
`profile` and `benchmark`. Artifacts default to `build_b24/`. B24 uses
`use_lock_race_condition_fix_auto`, as B16 does. The state checks of
[B16](b16-megakernel.md) apply unchanged, with the wave transitions at rows
7/8 and 15/16 and the tile boundaries of the three-group block layout.
