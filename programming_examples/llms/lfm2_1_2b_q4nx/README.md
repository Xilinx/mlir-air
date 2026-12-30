# LFM2-1.2B Q4_0 chatbot on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Prefill and decode for
[`LiquidAI/LFM2-1.2B`](https://huggingface.co/LiquidAI/LFM2-1.2B) on NPU2
(AIE2P), with Q4_0 weights (per-block symmetric 4-bit, `w = q * scale`). The
host does the embedding, sampling, chat template and streaming between tokens.

LFM2 is a hybrid conv-attention model: 6 of its 16 layers are attention and the
other 10 are `Lfm2ShortConv`, a gated causal depthwise convolution. The schedule
is irregular (attention at layers 2, 5, 8, 10, 12, 14).

## Run

Prerequisites:

```bash
source utils/env_setup.sh
pip install -r requirements.txt        # huggingface_hub, safetensors, transformers
export HF_TOKEN=...                    # checkpoint + tokenizer download
```

`MODEL_SOURCE` (default `LiquidAI/LFM2-1.2B`) is the checkpoint. It is
quantized to Q4_0 on load.

```bash
make compile          # build the prefill (no weights needed)
make compile-decode   # build the decode (no weights needed)
make run              # run inference
make profile          # run with the profiling summary
make chat             # interactive multi-turn chat, streaming
make ask PROMPT="What is the capital of France?"   # single turn
make verify           # top-k token-set gate
```

`make help` lists every target and option.

## Verification

`make verify` runs the shared top-k token-set inclusion gate in `llms/verify/`
through [`verify_adapter.py`](verify_adapter.py), 2 prompts x 32 greedy tokens,
k=5; `make verify-full` runs the full prompt set. The reference is the HF
`LiquidAI/LFM2-1.2B` model in bf16 with each quantized weight replaced by the
same Q4_0 round trip the NPU uses, so the gate measures the device rather than
the quantization. `make verify` is the gate; the others below localize a
failure.

| gate | what it covers | pass condition |
|---|---|---|
| `python3 lfm2_1_2b_q4nx_weights.py --gate` | Q4_0 round trip on a real tensor | cosine > 0.99 |
| `make fused-prefill` / `fused-prefill-long` | fused prefill only, vs the fp32 reference | logit cosine and first token |
| `make verify-paris` | per-op prefill only: weights, layer schedule, GEMM operand order | first token `" Paris"` |
| `make decode-gate` | decode only, both layer types, no prefill | per-layer logits and ShortConv state |
| `make diagnosis` | single-prompt run through the verify runner; this adapter exposes no per-layer outputs | none |

`make decode-gate` uploads zero q-norm weights, which makes the attention
softmax uniform. That removes the score scale from the comparison but leaves
RoPE, QK-norm and the score path uncovered; `make verify` covers them. Its
cosine against the f32 reference falls with depth from bf16 rounding alone;
`LAYERS=N` builds only the first N layers to bisect.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

16 layers (6 attention + 10 ShortConv), emb 2048, 32 heads / 8 KV heads,
head_dim 64, hidden 8192, conv_dim 2048, 3 conv taps, vocab 65536, QK-norm,
RoPE theta 1e6.

```
                        ATTENTION (6)              SHORTCONV (10)
                    ---------------------    --------------------------
  RMSNorm(operator_norm) for both
                        Q/K/V proj               in_proj -> [B | C | x]
                        QK-norm (per head)       h = B * x
                        RoPE (theta 1e6)         h = causal_dwconv(h, 3 taps)
                        FlashAttention           y = C * h
                    ------------- both then: -------------
        out_proj -> +residual -> RMSNorm(ffn_norm) -> SwiGLU FFN -> +residual
```

`out_proj` is 2048x2048 for both block types, so the layer's tail (`out_proj`,
residual, FFN) is the same for both.

The weights are quantized once from the bf16 checkpoint to the symmetric Q4_0
grid the kernels use (no offset term, 32-element groups along the reduction
dim).

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), model entry `lfm2_1_2b_q4nx`
in [`models.py`](../shared/fused_prefill/models.py), LFM2 layers in
[`lfm2.py`](../shared/fused_prefill/lfm2.py); the prompt routing is decided in
`shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=lfm2-1.2b`;
both layer types run in one decode dispatch.

The prefill hands the decode two kinds of state. Attention layers seed the KV
cache; ShortConv layers seed their carried convolution state, the last
`conv_L_cache - 1` rows of the gated signal `h` before the convolution, which is
the left pad the next token's convolution consumes.

| file | role |
|---|---|
| `lfm2_1_2b_q4nx_inference.py` | driver for `run`, `profile`, `chat` and `ask` |
| `lfm2_1_2b_q4nx_prefill.py` | per-op prefill driver (`compile-prefill`, `verify-paris`, `profile-prefill`) |
| `lfm2_1_2b_q4nx_weights.py` | Q4_0 loader (HF bf16 to Q4_0) and the config |
| `lfm2_1_2b_q4nx_decode_gate.py` | `make decode-gate` |
| `verify_adapter.py` | binds this model to the shared `verify/` runner |
