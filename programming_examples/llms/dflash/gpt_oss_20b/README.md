# GPT-OSS-20B DFlash on NPU2

This example runs openai/gpt-oss-20b, a mixture-of-experts model (24 layers,
32 experts, 4 per token, sliding-window attention with sinks on every other
layer), with the official `z-lab/gpt-oss-20b-DFlash` drafter. Prompt prefill,
the eight-token target verification and the drafter run on the NPU. The CPU
tokenizes prompts, projects the drafter's context K/V from the target's
features, applies greedy acceptance and manages the committed KV positions.

The target's weights are FastFlowLM's GPT-OSS-20B Q4NX bundle (Q4_1 attention,
MXFP4 experts), as [gpt_oss_20b_q4nx](../../gpt_oss_20b_q4nx) uses them, read in
their own block layout. Each round is B8: the last committed token and seven
draft candidates, checked by the target in one pass.
[gpt_oss_20b_dflare](../gpt_oss_20b_dflare/README.md) runs the same target with
the DFlare drafter.

## Run

Use the normal MLIR-AIR environment, including XRT, MLIR-AIE and Peano, and
source `utils/env_setup.sh` as for the other `llms` examples.

```sh
cd programming_examples/llms/dflash/gpt_oss_20b
python -m pip install -r requirements.txt
make weights        # Once: the pinned inputs; the target and the drafter packed
make compile        # The target's verify pass and LM head, and the drafter
make run PROMPT="Explain speculative decoding." N_TOKENS=128
make chat           # Load once, then stream responses to independent prompts
```

The NPU needs its full eight-column NPU2 partition. The target's weights take
about 13.5 GB of device memory and stay resident; `make weights` lays them out
for the verify pass once and caches the result. Prefill runs on the same verify
pass, eight prompt tokens per dispatch, so it needs no build or weights of its
own; prompts can be up to 2048 tokens.

The model answers in OpenAI's harmony format: a reasoning (analysis) channel,
then the final answer; `run` streams both. The chat template writes the current
date into the system message. The example pins that date (`CHAT_DATE` in
`model_spec.py`), so a prompt's tokens, and the saved benchmark states, do not
change from day to day.

### Models and caches

| Resource | Revision |
|---|---|
| `FastFlowLM/GPT-OSS-20B-NPU2` target Q4NX bundle | `v0.9.20-merge-lm-head` (`552ae22e7e87644427de4720ecba52ee57d5084e`), as `gpt_oss_20b_q4nx` pins it |
| `openai/gpt-oss-20b` tokenizer and chat template | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| `z-lab/gpt-oss-20b-DFlash` drafter | `d53f6551543204c859e8bbaaddbd15d11b447af9` |

The drafter's layers are quantized from BF16 to the bundle's Q4_1 blocks. It
has no embedding or vocabulary head of its own and uses the target's.

| Cache | Default | Override |
|---|---|---|
| Original snapshots | Standard Hugging Face cache | `HF_HOME` / `HF_HUB_CACHE` |
| Target layers in the verify pass's layout | `~/.cache/mlir-air/dflash/gpt_oss_20b/layers24` | `DFLASH_CACHE_DIR` (the root) |
| Target LM head | Same root, `lm_head` | |
| Packed drafter | Same root, `draft/dflash` | |
| Model-specific prompt states | Same root, `benchmark-dflash-npu-v1` | Make: `BENCHMARK_BUNDLE` |
| Compiled programs | `build/` | Make: `BUILD_DIR` |

`GPT_OSS_FLM_DIR` names a local copy of the bundle and `DFLASH_DRAFT_SNAPSHOT`
one of the drafter. Each cache records what it was made from and is rebuilt
when that changes. The packed target is about 13 GB: keep the cache root on a
local disk.

## Verification

```sh
make verify-host        # Host unit tests; no NPU, weights or build
make verify             # Host tests; the DFlash loop against its oracle; the target against the CPU reference
```

`make verify` runs two device checks. The loop check compares DFlash with the
same target run one token at a time. The verify pass routes all eight rows
through one union of experts, so a row can round differently in a block than
alone. DFlash must match the oracle up to the oracle's first tie, two logits
one BF16 step apart, pick one of the two there, and keep the committed
KV within 1/8 of each layer's largest value until then; repeated prefills and
repeated DFlash runs must be bit-exact. The model check runs all 24 layers on
eight tokens at contexts of 20, 140 and 600 positions and compares their argmax
with the float64 CPU reference of [gpt_oss_20b_q4nx](../../gpt_oss_20b_q4nx)
(which that example checks against HF transformers), allowing the same ties.

## Performance

Acceptance and speedup over B1 decode are on the nightly page:
[speculative decoding](https://xilinx.github.io/mlir-air/dev/llms/#speculative-decoding).

```sh
make profile            # Fixed prompt; NPU prefill + DFlash decode
make compile-baseline   # llms/gpt_oss_20b_q4nx's B1 decode, 4096 positions
make full20             # Nightly cohort: four prompts from each of five datasets
make full80             # Optional: sixteen prompts from each dataset
make benchmark          # DFlash-only Full80
```

The benchmark studies use the shared fixed cohort and timing of the other
DFlash examples (see [qwen3_8b](../qwen3_8b/README.md)): greedy decoding, a
2048-token cap, EOS stopping and one pass per engine, both engines on identical
saved prefill states, prepared on the NPU with the drafter's taps. The B1
baseline is [gpt_oss_20b_q4nx](../../gpt_oss_20b_q4nx)'s decode, all 24 layers
and the LM head in one dispatch, built for the target's 4096 positions. Its
cache length is compiled in and it reads the whole cache each step, so it is
slower per token than a build for fewer positions would be.

## Design

### Mapping

The verify pass is one dispatch of 24 waves, one per layer
([`layers24.py`](layers24.py); [ARCHITECTURE.md](ARCHITECTURE.md) describes the
tile map, the operand precision and the AIR limits it works within):

- The 4 x 4 array in columns 2 to 5 runs Q, K and V (Q4_1), the O projection as
  per-column partials, then the MoE in turns of four experts, one per column,
  with the clamped SwiGLU on the cores.
- Four attention pairs in columns 0, 1, 6 and 7 hold one KV head per core: bias
  and YaRN RoPE on a pre core, then the attention with its sink over the cache
  in 16-key blocks, with the sliding window on every other layer.
- Two residual cores keep the eight rows' hidden state in float32 across the
  waves and compute both RMSNorms and the router logits. The columns' partial
  sums reach them in the order the columns finish, so during a sum they hold
  h as int32 multiples of a power-of-two grid per 8 dims (2^-16 of the
  group's largest value; a partial up to 2^12 times that value fits, a larger
  one stops the run). Integer adds are exact, so the verify and the drafter
  are bit-repeatable. A planner core picks each row's top 4 and the union of
  the block's experts; a controller core
  starts each turn's expert weight transfers itself, two turns ahead.
- Every matmul operand is BFP16 in two limbs: the activations' outlier
  dimensions need about 14 bits.

The position, the window and the cache block range are run-time scalars, so
one build serves every position. A verify's cost grows with the number of
four-expert turns the block's union needs; expert weight transfers dominate it.
A second program
runs the 8-row Q4_1 LM head in seven dispatches.

The drafter (8 layers, hidden 2880, 64 query and 8 KV heads of 64, attention
biases and q/k norms, YaRN RoPE, no causal mask) runs on the NPU as two
dispatches: its 8 layers as one dispatch of 8 waves, laid out as the verify
pass without the MoE (`drafter_npu_fused.py`), then the target's vocabulary
head on all 32 cores (`drafter_npu_head.py`); `prepare_draft.py` packs its
weights. Its context prepass (`prepass.py`) runs on the host as the drafter
takes each block's committed rows. `draft_runtime.py` connects both to
the shared DFlash loop. `drafter_torch.py` is the same drafter in torch, the
reference the NPU drafter is checked against.

### Files

| File | |
|---|---|
| `dflash_model.py`, `model_spec.py`, `model_paths.py` | The model pair for the shared DFlash code: checkpoints, caches, selected configuration |
| `target_runtime.py`, `npu_prefill.py` | The verify pass behind the shared decoder interface; prefill on it |
| `draft_weights.py`, `draft_runtime.py` | The drafter checkpoint's checks; the drafter and its context prepass behind the shared interface |
| `drafter_npu_fused.py`, `drafter_npu_head.py`, `drafter_npu.py`, `prepare_draft.py`, `prepass.py`, `kernels/draft_head.cc` | The NPU drafter: its one-dispatch body and head, shared pieces and per-layer programs, weight packing, host context prepass |
| `drafter_torch.py` | The drafters in torch: the NPU drafter's reference |
| `layers24.py` | The 24-wave verify body, its weight packing and its `Fused24` runtime; `--s4` is the model check |
| `verify_b8.py` | The LM head program and shared runtime pieces; also the verify as per-layer dispatches |
| `model_b8.py` | Geometry, the two-limb BFP16 operand format, emulations of the kernels' arithmetic, float64 references of one layer |
| `kernels/` | The cores still in C++ (`moe16.cc`, `draft_head.cc`) and the 8-row kernels they include (`q41_b8.cc`, `mx_b8.cc`) |
| `q41_gen.py` | The Q4_1 8-row kernel's per-dispatch object (`q41_b8.o`) as generated assembler functions; `--sim` checks the schedule against its numpy model |
| `mx_gen.py` | The same for the MXFP4 8-row kernel (`mx_b8.o`): block, block pair and clamped SwiGLU |
| `plan_gen.py` | The same for the MoE planner (`plan_b8.o`): router logits, the rows' bfp16 tiles, top 4 and the plan |
| `attn_gen.py` | The same for attention on 8 token rows (`attn_b8.o`): q tiles, key blocks with online softmax, the output tiles; and the attention programs' cores around them (`attn16.o`, `attn16pre.o`, `layers24_attn.o`, `draft_attn.o`, `draft_pre.o`) |
| `layers24_gen.py` | The same for the one-dispatch program's planner and controller (`layers24_plan.o`), its residual cores (`layers24_res.o`) and its array (`layers24_array.o`, which takes its block functions from `q41_gen.py` and `mx_gen.py`); the fused drafter's array (`draft_array.o`) |
| `baseline.py`, `build_baseline.py` | The B1 decode of `gpt_oss_20b_q4nx` for the paired studies |
| `kernel_tests/`, `stage_b8.py`, `check_reference.py` | Development: one device test per kernel and per dispatch; the verify with the device's matmuls and host glue; the float64 layer against the CPU model |
| `stage_dflare.py`, `stage_dflare24.py`, `drafter_npu_stage.py`, `tests/check_drafter.py` | Development: the speculative loop before the shared framework; the NPU drafter's checks against torch |
| `tests/` | Host unit tests (`make verify-host`) |

The development checks need the bundle and, except `tests/`, an NPU:

```sh
python kernel_tests/q41_b8.py                    # each kernel test prints PASS!
python check_reference.py                        # float64 layer vs the CPU model
python layers24.py --time-at 140,1016 --ntime 5  # verify pass timing
```
