# GPT-OSS-20B DFlare on NPU2

This example runs openai/gpt-oss-20b with the official
`AngelSlim/Gpt-oss-20b-dflare` drafter ([DFlare](https://arxiv.org/abs/2606.02091)).
Prompt prefill, the eight-token target verification and the drafter run on
the NPU. The CPU tokenizes prompts, projects the drafter's context K/V from the
target's features, applies greedy acceptance and manages the committed KV
positions.

DFlare keeps DFlash's block-diffusion drafting and target verification. Only
the drafter differs:

| | DFlash (`../gpt_oss_20b`) | DFlare (this example) |
|---|---|---|
| Target layers tapped | 5 (`target_layer_ids` 1, 6, 11, 16, 21) | 7 (1, 4, 7, 12, 15, 18, 21) |
| Feature fusion | one FC over the concatenated taps, shared by every draft layer | per draft layer, a softmax-weighted sum of the taps (BF16, one rounding), then the shared hidden norm |
| Context K/V | the draft layer's `k_proj`/`v_proj` | separate `k_proj_target`/`v_proj_target`; block tokens keep `k_proj`/`v_proj` |
| Draft layers | 8 | 8 |

The target, its NPU programs, its packed weights and the NPU prefill are the
GPT-OSS-20B DFlash example's; this directory selects the DFlare drafter and
its seven-tap prompt states. Its `model_spec.py` and `model_paths.py` change
only the drafter's fields, its entry scripts run the DFlash example's with
them, and its Makefile is the DFlash example's with `ARCH=dflare`.

## Get started

Use the environment described in [the GPT-OSS-20B DFlash
example](../gpt_oss_20b/README.md).

```sh
cd programming_examples/llms/dflash/gpt_oss_20b_dflare
python -m pip install -r ../gpt_oss_20b/requirements.txt
make weights        # Once: the pinned inputs; the target and the drafter packed
make compile        # The target's verify pass and LM head, and the drafter
make run PROMPT="Explain speculative decoding." N_TOKENS=128
make chat           # Load once, then stream responses to independent prompts
```

## Models and caches

| Resource | Revision |
|---|---|
| `FastFlowLM/GPT-OSS-20B-NPU2` target Q4NX bundle | `v0.9.20-merge-lm-head` (`552ae22e7e87644427de4720ecba52ee57d5084e`) |
| `openai/gpt-oss-20b` tokenizer and chat template | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| `AngelSlim/Gpt-oss-20b-dflare` drafter | `7c4c0a31ad7b387a4c2c67350c3d86776844c034` |

| Cache | Default | Override |
|---|---|---|
| Target layers and LM head | `~/.cache/mlir-air/dflash/gpt_oss_20b/layers24`, `lm_head`, shared with `../gpt_oss_20b` | `GPT_OSS_DFLASH_CACHE` (the root) |
| Packed drafter | Same root, `draft/dflare` | |
| Model-specific prompt states | Same root, `benchmark-dflare-npu-v1` | Make: `BENCHMARK_BUNDLE` |
| Compiled programs | `build/` | Make: `BUILD_DIR` |

`DFLARE_DRAFT_SNAPSHOT` can point to a local copy of the pinned drafter.

## Verification and benchmarks

```sh
make verify-host        # This example's and the DFlash example's host unit tests
make verify             # Host tests; the DFlare loop against its oracle; the target against the CPU reference
make profile            # Fixed prompt; NPU prefill + DFlare decode
make compile-baseline   # llms/gpt_oss_20b_q4nx's B1 decode, 4096 positions
make full20             # Nightly cohort: four prompts from each of five datasets
make full80             # Optional: sixteen prompts from each dataset
make benchmark          # DFlare-only Full80
```

The checks, their tie rule and tolerances, and the benchmark protocol are the
DFlash example's; see [its README](../gpt_oss_20b/README.md#verification-and-benchmarks).
The first study prepares and caches NPU-prefill states with the seven DFlare
taps for the requested cohort from
[the shared prompt manifest](../common/benchmark/prompts.json).

Full20 on one Strix Halo NPU2 machine (decode tokens per second):

| Dataset | B1 | DFlare | Speedup | Tokens per round |
|---|---|---|---|---|
| GSM8K | 15.9 | 26.8 | 1.68x | 5.32 |
| MATH-500 | 15.8 | 29.9 | 1.89x | 5.71 |
| HumanEval | 15.8 | 22.8 | 1.44x | 4.59 |
| MBPP | 15.9 | 25.1 | 1.58x | 4.99 |
| MT-Bench | 15.8 | 21.3 | 1.34x | 4.08 |
| All | 15.8 | 24.6 | 1.55x | 4.83 |

DFlare accepts more of each block than DFlash (4.83 tokens per round against
4.44) at about the same cost per round: 166 ms of verification, 25 ms of drafting and
4 ms for the context prepass and its upload.
