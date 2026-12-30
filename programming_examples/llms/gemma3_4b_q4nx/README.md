# GEMMA3-4B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Gemma3-4B (text) end to end on the NPU, prefill and decode, with Q4NX weights
dequantized on the cores.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: the `FastFlowLM/Gemma3-4B-NPU2` bundle (a single `model.q4nx`) from
  the Hub. `MODEL_SOURCE=<repo id | local dir | model.q4nx path>` overrides it.
- Python deps on top of the base environment: `pip install -r requirements.txt`

```bash
make compile          # build the prefill and the decode (weight-free)
make verify           # correctness gate, 2 prompts; verify-full runs them all
make run              # greedy decode of the canonical prompt, *** PARIS *** check
make ask PROMPT="What is the capital of France?" N_TOKENS=32
make profile N_TOKENS=64
make run MODEL_SOURCE=/path/to/Gemma3-4B-NPU2
```

`make help` lists every target and option, including the separate prefill and
decode builds.

## Verification

`make verify` runs the shared `llms/verify/` gate through
[`verify_adapter.py`](verify_adapter.py): top-k token-set inclusion (k=5,
first divergence over 32 greedy tokens) of the NPU run against an HF bf16
reference, on the same path as `make run`. It runs 2 prompts; `make verify-full`
runs every prompt in the shared prompt file.

The reference is `unsloth/gemma-3-4b-it`. FastFlowLM's model card for the
bundle declares `base_model: google/gemma-3-4b-it`; the unsloth mirror carries
the same weights without Google's manual license gate.

Gemma3-4B is multimodal: `AutoModelForCausalLM` returns
`Gemma3ForConditionalGeneration`, and the gate compares its text-only forward.
Only the text half is implemented on the NPU.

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
| model dim / head dim | 2560 / 256 |
| attention | 8 query heads, 4 KV heads (GQA 2), scale 0.0625 |
| MLP | intermediate 10240, GELU-tanh |
| layers / vocab | 34 / 262208 (tied embeddings) |
| norms | 4 per layer (input, post-attention, pre-ffn, post-ffn), `1+w` fold, eps 1e-6 |
| RoPE | dual theta: local 1e4, global 1e6 (linear x8), pattern 5 local : 1 global |
| extras | QK-norm, sliding window 1024 on local layers, embedding scale sqrt(2560) |

Gemma norms each sublayer's output before the residual add (`O -> norm ->
+residual`, `down -> norm -> +residual`), unlike the Llama/Qwen layer.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), model entry `gemma3_4b_q4nx`
in [`models.py`](../shared/fused_prefill/models.py); the prompt routing is
decided in `shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=gemma3-4b`.

The model-specific parts are the ones in the config above: the 4-norm sandwich,
GELU-tanh, QK-norm, the per-layer choice of sliding-window or global attention
with its RoPE theta, and the embedding scale.

| file | role |
|---|---|
| `gemma3_4b_q4nx_inference.py` | driver for `run`, `ask` and `profile` |
| `gemma3_4b_q4nx_prefill.py` | per-op prefill driver (`compile-prefill`, `prefill`, `verify-paris`) |
| `gemma3_4b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, numpy reference |
| `gemma3_4b_q4nx_requant.py` | Q4NX re-quantization helper |
| `verify_adapter.py` | binds this model to the shared `verify/` runner |

## Known limitations

- `make verify-full` can fail on a formatting near-tie from 4-bit drift (the
  NPU picks `"Let"` where the bf16 reference picks `"**"` after `"\n\n"`, and
  only one direction of the top-5 check holds). The gate is the 2-prompt
  `make verify`.
