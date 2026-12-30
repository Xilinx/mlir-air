# QWEN2.5-7B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Qwen2.5-7B-Instruct end to end on the NPU, prefill and decode, with Q4NX
weights dequantized on the cores.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: the ungated `Qwen/Qwen2.5-7B-Instruct` checkpoint, quantized at
  load (see [Weights](#weights))
- Python deps on top of the base environment: `pip install -r requirements.txt`
- Enough host RAM to hold the bf16 checkpoint and its quantized copy together
  during the load

```bash
make compile          # build the prefill and the decode (weight-free)
make verify           # correctness gate, 2 prompts; verify-full runs them all
make run              # greedy decode of the canonical prompt, *** PARIS *** check
make ask PROMPT="What is the capital of France?" N_TOKENS=32
make chat N_TOKENS=64 # interactive, streaming
make profile N_TOKENS=64
```

`make help` lists every target and option, including the separate prefill and
decode builds.

### Weights

The example quantizes the upstream bf16 checkpoint itself:

```bash
make run                                   # MODEL_SOURCE=Qwen/Qwen2.5-7B-Instruct
make run MODEL_SOURCE=/path/to/checkpoint  # or a local checkpoint dir
```

Every projection is rounded onto the Q4NX grid at load by one quantizer
(`requant_q4k` in [`shared/infra/host_weights.py`](../shared/infra/host_weights.py)),
so prefill and decode see the same 4-bit weights. Norms and the q/k/v biases stay bf16. A directory holding a
`model.q4nx` bundle in the Llama/Qwen3 nibble layout is also accepted as
`MODEL_SOURCE`.

## Verification

`make verify` runs the shared `llms/verify/` gate through
[`verify_adapter.py`](verify_adapter.py): top-k token-set inclusion (k=5,
first divergence over 32 greedy tokens) of the NPU run against an HF bf16
reference, on the same path as `make run`. It runs 2 prompts; `make verify-full`
runs every prompt in the shared prompt file.

The reference is `Qwen/Qwen2.5-7B-Instruct`, the checkpoint the NPU weights are
quantized from, so the gate measures the 4-bit loss. It is ungated. It is not
`Qwen2.5-7B-Instruct-1M`, which has the same geometry but RoPE theta 1e7.

`make verify-paris` checks the first token of the canonical prompt on the
prefill alone (no decode, no reference). `make run` prints a `*** PARIS ***`
verdict; this is a demo check, not the gate.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

| | |
|---|---|
| model dim / head dim | 3584 / 128 |
| attention | 28 query heads, 4 KV heads (GQA 7), scale 1/sqrt(128) |
| MLP | intermediate 18944, SwiGLU |
| layers / vocab | 28 / 152064, untied (a separate Q4NX `lm_head`) |
| norms | 2 per layer (input, post-attention), eps 1e-6 |
| RoPE | theta 1e6, half-split |
| extras | q/k/v projection bias; no QK-norm, no sliding window, no embedding scale |

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), model entry `qwen25_7b_q4nx`
in [`models.py`](../shared/fused_prefill/models.py); the prompt routing is
decided in `shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=qwen2.5-7b`.

The q/k/v projection bias is added before RoPE (`HAS_QKV_BIAS` in the decode).
The 28 layers of Q4NX weights plus the LM head exceed the 4 GiB a shim BD offset
can address, so the decode splits its weights over several buffers
(`DECODE_WGROUP` in the model's `fused_decode.py` entry) and still runs in one
dispatch.

| file | role |
|---|---|
| `qwen25_7b_q4nx_inference.py` | driver for `run`, `ask`, `chat` and `profile` |
| `qwen25_7b_q4nx_prefill.py` | per-op prefill driver (`compile-prefill`, `prefill`, `verify-paris`) |
| `qwen25_7b_q4nx_weights.py` | weight sources (HF quantize-on-load or a `model.q4nx` bundle), numpy reference |
| `qwen25_7b_q4nx_requant.py` | builds the decode's quantized weight cache |
| `verify_adapter.py` | binds this model to the shared `verify/` runner |
