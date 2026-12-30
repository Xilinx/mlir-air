# Llama-3.1-8B Q4NX on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Prefill and decode for Llama-3.1-8B-Instruct on NPU2 (AIE2P), with Q4NX weights
(per-block 4-bit affine quantization, `w = q*scale + min`) from FastFlowLM's
`model.q4nx` bundle. The host does the embedding, sampling, chat template and
streaming between tokens. `make verify` compares against the HF bf16 checkpoint
`NousResearch/Meta-Llama-3.1-8B-Instruct`.

## Run

Prerequisites:

- NPU2 + XRT, Peano (`PEANO_INSTALL_DIR`), and `source utils/env_setup.sh ...`.
- `pip install -r requirements.txt`.
- `make compile-decode` needs an external `llvm-link` on `PATH` that Peano
  accepts. Its preflight checks the version; see
  [`fused_decode` Reproducibility](../../fused_decode/README.md#reproducibility-toolchain).
- Host memory for the decode weights, which alone exceed 4 GiB.

```bash
make compile          # build the prefill (no weights needed)
make compile-decode   # build the decode (no weights needed)
make run              # run inference
make chat             # interactive chat, streaming; each turn is independent
make ask PROMPT="What is the capital of France?"   # single turn
make profile          # run with the profiling summary
make verify           # top-k token-set gate: NPU q4nx vs HF bf16
```

`make help` lists every target and option.

### Data

`MODEL_SOURCE` (exported as `Q4NX_MODEL_SOURCE`) is the Q4NX bundle: an HF repo
id (default `FastFlowLM/Llama-3.1-8B-NPU2`), a local directory or a
`model.q4nx` path. It holds the per-layer Q4NX projections, the bf16 norms and
embedding, and a quantized `lm_head`. The decode re-quantizes the weights once
and caches them under `.decode_wcache/`; `make clean` keeps that cache.

`python3 llama31_8b_q4nx_weights.py` prints the cosine of each dequantized
layer-0 projection and the LM head against the HF bf16 weights.

Nothing compiled is committed; `make compile` and `make compile-decode` rebuild
every artifact from source.

## Verification

`make verify` runs the shared top-k token-set inclusion gate in `llms/verify/`
through `verify_adapter.py` (rule in [`verify/README.md`](../verify/README.md)):
NPU q4nx against HF bf16, 32 greedy tokens on each of 2 prompts. `make verify-full` runs
the full prompt set. `make verify-replay` runs the same gate with the prompt
replayed through the decode, so the first token comes from the decode's LM head.
`make diagnosis` is an informational single-prompt lens.

The reference is `NousResearch/Meta-Llama-3.1-8B-Instruct`, an ungated re-upload
of the `meta-llama` checkpoint the bundle names as its `base_model`, so CI needs
no license grant. With Meta's license accepted, `MODEL_CHOICES` in
`verify_adapter.py` can point at `meta-llama` instead.

`make verify-paris` is a prefill-only weight-integrity check: for
"The capital city of France is called" the first token must be 12366
(`" Paris"`). It needs no decode build and no HF reference. `make gen` runs the
same prompt end to end. The bare "The capital of France is" is not used: on it
this model, and the HF bf16 reference, rank `" a"` just above `" Paris"`.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

32 layers, emb_dim=4096, n_heads=32, head_dim=128, n_kv_heads=8 (GQA group=4),
hidden_dim=14336, vocab_size=128256, rope_theta=500000 with llama3 rope scaling
factor 8.0, eps=1e-5, no QK-norm, no bias.

Two differences from Llama-3.2 change the code path:

- Untied LM head: `tie_word_embeddings=false`, and the bundle's quantized
  `lm_head` is the real head, unrelated to `embed_tokens`. The requant runs with
  `tie_lm_head=False`.
- RoPE scaling factor 8.0, not Llama-3.2's 32.0.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), with this model's
`llama31_8b_q4nx` entry in `models.py`; how a prompt is routed is decided in
`shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=llama-3.1-8b`,
driven by `q4nx_decode_8b.py` and built into this directory by
`make compile-decode`. The decode weights exceed the 4 GiB one shim BD
addresses, so they are split over several buffers, each addressed from its own
base. `llama31_8b_q4nx_inference.py` drives both. `llama31_8b_q4nx_prefill.py` is
the per-op prefill that `make compile-prefill`, `make verify-paris` and
`make profile-prefill` use; `decode_bringup_8b.py` runs the decode alone.
