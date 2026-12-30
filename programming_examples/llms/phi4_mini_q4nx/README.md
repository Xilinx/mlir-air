# Phi-4-mini Q4NX on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Prefill and decode for `microsoft/Phi-4-mini-instruct` on NPU2 (AIE2P), with Q4NX
weights (per-block 4-bit affine quantization, `w = q*scale + min`) from
FastFlowLM's `model.q4nx` bundle. The host does the embedding, sampling, chat
template and streaming between tokens. `make verify` compares against the HF
bf16 checkpoint `microsoft/Phi-4-mini-instruct`.

## Run

Prerequisites:

- NPU2 + XRT, Peano (`PEANO_INSTALL_DIR`), and `source utils/env_setup.sh ...`.
- `pip install -r requirements.txt`.
- `make compile-decode` needs an external `llvm-link` on `PATH` that Peano
  accepts. Its preflight checks the version; see
  [`fused_decode` Reproducibility](../../fused_decode/README.md#reproducibility-toolchain).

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
id (default `FastFlowLM/Phi4-mini-Instruct-NPU2`), a local directory or a
`model.q4nx` path. It holds the per-layer Q4NX projections, the bf16 norms and
embedding, a quantized `lm_head` and the LongRoPE factor tables. The decode
re-quantizes the weights once and caches them under `.decode_wcache/`;
`make clean` keeps that cache.

HF stores Phi-4's attention and MLP inputs fused (`qkv_proj`, `gate_up_proj`);
the bundle already splits them into q/k/v and gate/up, so the loader does no
unfusing. `python3 phi4_mini_q4nx_weights.py` prints the cosine of each
dequantized layer-0 projection against the HF bf16 weights.

Nothing compiled is committed; `make compile` and `make compile-decode` rebuild
every artifact from source.

## Verification

`make verify` runs the shared top-k token-set inclusion gate in `llms/verify/`
through `verify_adapter.py` (rule in [`verify/README.md`](../verify/README.md)):
NPU q4nx against HF bf16, 32 greedy tokens on each of 2 prompts. `make verify-full` runs
the full prompt set. `make verify-replay` runs the same gate with the prompt
replayed through the decode, so the first token comes from the decode's LM head.
`make diagnosis` is an informational single-prompt lens.

The decode's LM head is quantized, and Phi-4's first-token distributions are
flat, so `make verify-replay` can miss where `make verify` passes. Both print
the path they ran (`[verify] path: ...`).

`make verify-paris` is a prefill-only weight-integrity check: for
"The capital of France is" the first token must be 12650 (`" Paris"`). It needs
no decode build and no HF reference. `make gen` runs the same prompt end to end.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

32 layers, emb_dim=3072, n_heads=24, head_dim=128, n_kv_heads=8 (GQA group=3),
hidden_dim=8192, vocab_size=200064, rope_theta=10000, eps=1e-5.
`tie_word_embeddings=true`: the LM head is the bf16 `embed_tokens`, and the
bundle's separate quantized `lm_head` is not used.

Model-specific:

- Partial rotary: `partial_rotary_factor=0.75`, so RoPE covers the leading 96 of
  128 head dims and the last 32 pass through.
- LongRoPE: the short factor table is all 1.0, so up to
  `original_max_position_embeddings=4096` the frequencies are plain
  `inv_freq(1e4, 96)`. The long table applies only past 4096.
- Tokenizer: o200k-based, no BOS. `"The capital of France is"` is
  `[976, 9029, 328, 10128, 382]` and `" Paris"` is `12650`.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), with this model's
`phi4_mini_q4nx` entry in `models.py`; how a prompt is routed is decided in
`shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=phi4-mini`,
driven by `q4nx_decode_phi4.py` and built into this directory by
`make compile-decode`. `phi4_mini_q4nx_inference.py` drives both.
`phi4_mini_q4nx_prefill.py` is the per-op prefill that `make compile-prefill`,
`make verify-paris` and `make profile-prefill` use; `decode_bringup_phi4.py` runs
the decode alone.
