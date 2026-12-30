# Qwen3-4B DFlare on NPU2

This example runs Qwen3-4B with the official `AngelSlim/Qwen3-4b-dflare`
drafter ([DFlare](https://arxiv.org/abs/2606.02091)). Target prefill, both
multi-token decoder forwards, and target-feature preparation run on the NPU.
The CPU tokenizes prompts, selects tokens, applies greedy acceptance, and
manages the committed KV positions.

DFlare keeps DFlash's block-diffusion drafting and target verification. Only
the drafter differs:

| | DFlash (`../qwen3_4b`) | DFlare (this example) |
|---|---|---|
| Target layers tapped | 5 | 9 (`target_layer_ids` 1, 5, ..., 33) |
| Feature fusion | one FC over the concatenated taps, shared by every draft layer | per draft layer, a softmax-weighted sum of the taps, then the shared hidden norm |
| Context K/V | the draft layer's `k_proj`/`v_proj` | separate `k_proj_target`/`v_proj_target`; block tokens keep `k_proj`/`v_proj` |
| Draft layers | 5 | 7 |

The target, its NPU program, its packed weights and the NPU prefill are the
Qwen3-4B DFlash example's; this directory adds the seven-layer drafter, the
DFlare context prepass and the nine-tap prompt states. Modules it does not
override are imported from `../qwen3_4b`.

B16 is the default, the drafter checkpoint's training block size: one known
token and fifteen candidates. `BLOCK_SIZE=8` selects the B8 mapping and
`BLOCK_SIZE=24` the [B24](../qwen3_4b/docs/b24-megakernel.md) mapping, an
execution configuration beyond the training block size.

## Run

Use the environment described in [the Qwen3-4B example](../qwen3_4b/README.md).

```sh
cd programming_examples/llms/dflash/qwen3_4b_dflare
python -m pip install -r ../qwen3_4b/requirements.txt
make download       # Once: pinned target, drafter, tokenizer and HF reference
make weights        # Once: target and drafter packed caches
make compile        # Target, drafter, NPU prepass and C2048 NPU prefill
make run PROMPT="Explain speculative decoding." N_TOKENS=128
make chat           # Load once, then stream responses to independent prompts
```

Pass `BLOCK_SIZE=8` to `compile`, `run`, `chat`, `verify`, `profile`,
`compile-baseline`, `full20`, `full80` and `benchmark` to use B8, or
`BLOCK_SIZE=24` for B24.

### Models and caches

| Resource | Revision |
|---|---|
| `FastFlowLM/Qwen3-4B-NPU2` target Q4NX | `07651f11cac70ff5b7a81731643dee6f6e7baee1` |
| `Qwen/Qwen3-4B` tokenizer and HF BF16 reference | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `AngelSlim/Qwen3-4b-dflare` official drafter | `71dcbb0645c9357c938ab4e30a677c5a63bff900` |

Drafter projection weights are quantized to group-32 Q4NX for the decoder, as
for DFlash. The context prepass uses the official BF16 fusion, hidden-norm and
target-side K/V weights with the standard BFP matrix primitive.

| Cache | Default | Override |
|---|---|---|
| Original snapshots | Standard Hugging Face cache | `HF_HOME` / `HF_HUB_CACHE` |
| Packed target | `~/.cache/mlir-air/dflash/qwen3_4b/target_requant_w2ch.npz`, shared with `../qwen3_4b` | `DFLASH_TARGET_CACHE` |
| Packed drafter | Same root, `dflare_draft_requant_w2ch.npz` | `DFLARE_DRAFT_CACHE` |
| Model-specific prompt states | `~/.cache/mlir-air/dflash/qwen3_4b_dflare/benchmark-npu-v1` | Make: `BENCHMARK_BUNDLE` |
| Compiled programs | `build/` (B16), `build_b8/` (B8), `build_b24/` (B24) | Make: `BUILD_DIR` |

`DFLASH_CACHE_DIR` changes the packed-weight root. `DFLARE_DRAFT_SNAPSHOT` can
point to a local copy of the pinned drafter.

## Verification

```sh
make verify             # Host checks, device state, prepass and loop checks; HF BF16 top-5 comparison
```

## Performance

Acceptance and speedup over B1 decode are on the nightly page:
[speculative decoding](https://xilinx.github.io/mlir-air/dev/llms/#speculative-decoding).

```sh
make profile            # Short fixed prompt; actual NPU prefill + decode
make compile-baseline   # Qwen3-4B B1 decoder
make full20             # Nightly cohort: four prompts from each of five datasets
make full80             # Optional: sixteen prompts from each dataset
make benchmark          # DFlare-only Full80
```

The first study prepares and caches NPU-prefill states with the nine DFlare
taps for the requested cohort from [the shared prompt manifest](../common/benchmark/prompts.json).
Its protocol and timing boundary are those of the other DFlash examples; see
[the Qwen3-8B README](../qwen3_8b/README.md#performance).

## Design

### Context prepass

The NPU prepass turns each committed row's nine target taps into the drafter's
context K/V in one dispatch per eight rows
([`build_dflare_module`](../common/build_prepass.py)):

1. Layer fusion: eight cores, one row each. For every draft layer, the
   coefficients times the taps are summed in FP32 from BF16 operands, rounded
   to BF16 once as the reference einsum does, and normalized.
2. Context projection: the shared BFP projection stage over the seven layers'
   concatenated target K/V weights; each output wave reads its own layer's
   features.
3. Key norm and RoPE, one layer at a time.

[`check_dflare_prepass.py`](../common/check_dflare_prepass.py) gates each stage
against its reference arithmetic and checks repeatability and padding isolation.
