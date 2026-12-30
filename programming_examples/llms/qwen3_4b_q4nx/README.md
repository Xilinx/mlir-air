# Qwen3-4B Q4NX on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Prefill and decode for Qwen3-4B on NPU2 (AIE2P), with Q4NX weights (per-block
4-bit affine quantization, `w = q*scale + min`) from FastFlowLM's `model.q4nx`
bundle. The host does the embedding, sampling, chat template and streaming
between tokens. `make verify` compares against the HF bf16 checkpoint
`Qwen/Qwen3-4B`.

## Run

Prerequisites:

- NPU2 + XRT, Peano (`PEANO_INSTALL_DIR`), and `source utils/env_setup.sh ...`.
- `pip install -r requirements.txt`.
- `make compile-decode` needs an external `llvm-link` on `PATH` that Peano
  accepts. Its preflight checks the version; see
  [`fused_decode` Reproducibility](../../fused_decode/README.md#reproducibility-toolchain).

```bash
make compile          # build the prefill and the decode (no weights needed)
make compile-decode   # build only the decode (no weights needed)
make run              # run inference; with no PROMPT, the Paris gate
make chat             # interactive chat, streaming; each turn is independent
make ask PROMPT="What is the capital of France?"   # single turn
make profile          # run with the profiling summary
make verify           # top-k token-set gate: NPU q4nx vs HF bf16
```

`make help` lists every target and option. `LBUILD` sets the longest context the
decode is built for; `make compile LBUILD=16` builds a small decode that is
enough for the Paris gate.

### Data

`MODEL_SOURCE` (exported as `Q4NX_MODEL_SOURCE`) is the Q4NX bundle: an HF repo
id (default `FastFlowLM/Qwen3-4B-NPU2`), a local directory or a `model.q4nx`
path. It holds the per-layer Q4NX projections and the bf16 norms and embedding.

Nothing compiled is committed; `make compile` rebuilds every artifact from
source.

## Verification

`make verify` runs the shared top-k token-set inclusion gate in `llms/verify/`
through `verify_adapter.py` (rule in [`verify/README.md`](../verify/README.md)):
NPU q4nx against HF bf16, 32 greedy tokens on each of 2 prompts. `make verify-full` runs
the full prompt set. `make diagnosis` is an informational single-prompt lens.

The reference is `Qwen/Qwen3-4B`, the `base_model` of
`FastFlowLM/Qwen3-4B-NPU2`. Qwen3 has one checkpoint for base and instruct, so
both `MODEL_CHOICES` map to it. It is ungated, so CI needs no license grant.

`make verify-paris` (also `make prefill`) is a prefill-only weight-integrity
check: for "The capital of France is" the first token must be 12095
(`" Paris"`). It needs no decode build and no HF reference. `make run` with no
`PROMPT` runs the same prompt end to end and prints a `*** PARIS ***` verdict
against a recorded greedy continuation.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

36 layers, emb_dim=2560, n_heads=32, head_dim=128, n_kv_heads=8 (GQA group=4),
hidden_dim=9728 (SwiGLU), vocab_size=151936, rope_theta=1e6 (half-split),
eps=1e-6, two RMSNorms per layer. QK-norm: an RMSNorm over head_dim on q and k
before RoPE. The query width (32 x 128 = 4096) differs from the model dim, so
o_proj is a 2560 x 4096 contraction. `tie_word_embeddings=true`: the LM head is
`embed_tokens`.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), with this model's
`qwen3_4b_q4nx` entry in `models.py`; how a prompt is routed is decided in
`shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=qwen3-4b` and
built into this directory by `make compile-decode`. With the head tied, the
decode re-quantizes `embed_tokens` for it (`qwen3_4b_q4nx_requant.py`).
`qwen3_4b_q4nx_inference.py` drives both. `qwen3_4b_q4nx_prefill.py` is the
per-op prefill that `make compile-prefill`, `make verify-paris` and
`make profile-prefill` use.
