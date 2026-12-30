# Llama-3.2-1B Q4NX on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Prefill and decode for Llama-3.2-1B on NPU2 (AIE2P), with Q4NX weights
(per-block 4-bit affine quantization, `w = q*scale + min`) from FastFlowLM's
`model.q4nx` bundle. The host does the embedding, sampling, chat template and
streaming between tokens. `make verify` compares against the HF bf16 checkpoint
`meta-llama/Llama-3.2-1B-Instruct`.

## Run

Prerequisites:

- NPU2 + XRT, Peano (`PEANO_INSTALL_DIR`), and `source utils/env_setup.sh ...`.
- `pip install -r requirements.txt`.
- HuggingFace access to the gated `meta-llama/Llama-3.2-1B-Instruct` (tokenizer
  and `make verify` reference): accept Meta's license, then `huggingface-cli login`
  or `export HF_TOKEN=<token>`. `Q4NX_TOKENIZER_DIR` can point at a local
  tokenizer directory instead.
- `make compile-decode` needs an external `llvm-link` on `PATH` that Peano
  accepts. Its preflight checks the version; see
  [`fused_decode` Reproducibility](../../fused_decode/README.md#reproducibility-toolchain).

```bash
make compile          # build the prefill (no weights needed)
make compile-decode   # build the decode (no weights needed)
make run              # run inference
make chat             # interactive multi-turn chat, streaming
make ask PROMPT="What is the capital of France?"   # single turn
make profile          # run with the profiling summary
make verify           # top-k token-set gate: NPU q4nx vs HF bf16
```

`make help` lists every target and option. `make chat` runs
`llama32_1b_q4nx_inference.py --interactive`; its `--help` lists the sampling
options.

### Data

`MODEL_SOURCE` (exported as `Q4NX_MODEL_SOURCE`) is the Q4NX bundle: an HF repo
id (default `FastFlowLM/Llama-3.2-1B-NPU2`), a local directory or a
`model.q4nx` path. It holds the per-layer Q4NX projections, the bf16 norms and
embedding, and a quantized `lm_head`. The decode derives its re-quantized weights
and the embedding/norm tables from the same bundle on first use and caches them
under `~/.cache/q4nx/`; `Q4NX_DECODE_WEIGHTS_NPZ` and `Q4NX_GOLDEN_DIR` supply
them instead.

Nothing compiled is committed; `make compile` and `make compile-decode` rebuild
every artifact from source.

## Verification

`make verify` runs the shared top-k token-set inclusion gate in `llms/verify/`
through `verify_adapter.py` (rule in [`verify/README.md`](../verify/README.md)):
NPU q4nx against HF bf16, 32 greedy tokens on each of 2 prompts. `make verify-full` runs
the full prompt set. `make diagnosis` is an informational single-prompt lens.

`make verify-paris` is a prefill-only weight-integrity check: for
"The capital of France is" the first token must be 12366 (`" Paris"`). It needs
no decode build and no HF reference.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

16 layers, emb_dim=2048, n_heads=32, head_dim=64, n_kv_heads=8 (GQA group=4),
hidden_dim=8192, vocab_size=128256, rope_theta=500000 with llama3 rope scaling
factor 32.0, eps=1e-5. `tie_word_embeddings=true`: the LM head is the bf16
`embed_tokens`, and the bundle's separate quantized `lm_head` is not used.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), with this model's
`llama32_1b_q4nx` entry in `models.py`; how a prompt is routed is decided in
`shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), which `make compile-decode` builds in that
directory. `llama32_1b_q4nx_inference.py` drives both. `llama32_1b_q4nx_prefill.py`
is the per-op prefill that `make compile-prefill`, `make verify-paris` and
`make profile-prefill` use.
