# QWEN3-8B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Qwen3-8B end to end on the NPU, prefill and decode, with Q4NX weights
dequantized on the cores.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: the `FastFlowLM/Qwen3-8B-NPU2` bundle (a single `model.q4nx`) from
  the Hub. `MODEL_SOURCE=<repo id | local dir | model.q4nx path>` overrides it.
- Python deps on top of the base environment: `pip install -r requirements.txt`

```bash
make compile          # build the prefill and the decode (weight-free)
make verify           # correctness gate, 2 prompts; verify-full runs them all
make run              # greedy decode of the canonical prompt, *** PARIS *** check
make ask PROMPT="What is the capital of France?" N_TOKENS=32
make chat N_TOKENS=64 # interactive, streaming; turns are independent
make profile N_TOKENS=64
make run MODEL_SOURCE=/path/to/Qwen3-8B-NPU2
```

`make help` lists every target and option, including the separate prefill and
decode builds.

## Verification

`make verify` runs the shared `llms/verify/` gate through
[`verify_adapter.py`](verify_adapter.py): top-k token-set inclusion (k=5,
first divergence over 32 greedy tokens) of the NPU run against an HF bf16
reference, on the same path as `make run`. It runs 2 prompts; `make verify-full`
runs every prompt in the shared prompt file.

The reference is `Qwen/Qwen3-8B`, the `base_model` on FastFlowLM's model card
for the bundle. Qwen3 ships base and instruct in one checkpoint, so both
`MODEL_CHOICES` map to it. It is ungated.

`make verify-paris` checks the first token of the canonical prompt on the
prefill alone (no decode, no reference). `make run` compares its output against
a recorded greedy continuation; this is a demo check, not the gate.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

| | |
|---|---|
| model dim / head dim | 4096 / 128 |
| attention | 32 query heads, 8 KV heads (GQA 4), scale 1/sqrt(128) |
| MLP | intermediate 12288, SwiGLU |
| layers / vocab | 36 / 151936, untied (a separate Q4NX `lm_head`) |
| norms | 2 per layer (input, post-attention), eps 1e-6 |
| RoPE | theta 1e6, half-split |
| extras | QK-norm (RMSNorm over head_dim, before RoPE); no sliding window, no embedding scale |

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), model entry `qwen3_8b_q4nx`
in [`models.py`](../shared/fused_prefill/models.py); the prompt routing is
decided in `shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=qwen3-8b`.

The 36 layers of Q4NX weights exceed the 4 GiB a shim BD offset can address, so
the decode splits its weights over several buffers (`DECODE_WGROUP` in the
model's `fused_decode.py` entry) and still runs in one dispatch.

| file | role |
|---|---|
| `qwen3_8b_q4nx_inference.py` | driver for `run`, `ask`, `chat` and `profile` |
| `qwen3_8b_q4nx_prefill.py` | per-op prefill driver (`compile-prefill`, `prefill`, `verify-paris`) |
| `qwen3_8b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, numpy reference |
| `qwen3_8b_q4nx_requant.py` | Q4NX re-quantization helper |
| `verify_adapter.py` | binds this model to the shared `verify/` runner |
