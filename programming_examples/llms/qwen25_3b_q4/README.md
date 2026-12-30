# Qwen2.5-3B Q4_0 prefill + decode on AMD NPU2 (MLIR-AIR)

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Qwen2.5-3B-Instruct end to end on the NPU, prefill and decode, with the 4-bit
weights of FastFlowLM's bundle dequantized on the cores. All 36 layers and the
LM head run on the NPU; the host only takes the argmax.

## Run

Weights: `FastFlowLM/Qwen2.5-3B-Instruct-NPU2` from the Hub, cached under
`~/.cache/huggingface/hub/`. `MODEL=<repo id | local dir | model.q4nx path>`
overrides it; a full-precision HF checkpoint also works and is quantized on load.

```bash
make compile          # build the prefill (weight-free)
make compile-decode   # build the decode (weight-free)
make gen              # end-to-end: prefill, then N_GEN decoded tokens
make run              # per-op prefill only: first token of "The capital of France is" is " Paris"
make fused-prefill    # fused prefill only, gated against the fp32 reference
make bench            # per-op prefill TTFT at BENCH_L
make weights          # weight-load smoke, layer 0
```

Correctness gates:

```bash
make verify           # top-k token-set inclusion vs HF bf16 (2 prompts x 32 tokens, k=5)
make verify-full      # the same over every prompt in the shared prompt file
make verify-paris     # per-op prefill first-token check (no decode, no reference)
make diagnosis        # single-prompt lens through the shared runner (informational)
```

`make help` lists every target and option.

## Verification

`make verify` runs the shared `llms/verify/` gate through
[`verify_adapter.py`](verify_adapter.py): at the first token where the NPU and
the HF bf16 reference disagree, each side's pick must be in the other's top-5,
over 32 greedy tokens, on the same prefill and decode as `make gen`. Because
every prompt runs 32 decode dispatches, a decode hang also fails the gate.

The reference is `Qwen/Qwen2.5-3B-Instruct`, the checkpoint the bundle was
quantized from.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures TTFT and decode, `make profile-fused-prefill`
the fused prefill and `make bench` the per-op prefill.

## Model config

36 layers, emb 2048, 16 heads x head_dim 128, 2 KV heads (GQA group 8),
hidden 11008, vocab 151936, RoPE theta 1e6, eps 1e-6, tied embeddings,
QKV bias, no QK-norm.

## Weights: Q4_0, not affine Q4NX

The FastFlowLM bundle is a `model.q4nx` container holding the Q4_0 variant:
`mins` is zero in every tensor and the nibbles are signed (`w = q*scale`,
`q` in [-8, 7], per 32-element group along the reduction dim; the scale may be
negative, the llama.cpp `d = max/-8` convention). Reading it as affine Q4NX
gives noise.

The bundle also folds an AWQ-style per-input-channel smoothing into the
weights: the RMSNorm weight absorbs `s` while q/k/v are divided by it, and the
`up` rows are scaled by `t` with `down`'s columns divided by it. Both are exact
rewrites, so the bundle is self-consistent, but a tensor-by-tensor comparison
against the HF checkpoint differs by design.

The shipped 4-bit codes are used as they are, without a dequantize/requantize
round trip, so prefill and decode see the same weight values. The QKV bias is
not quantized and stays bf16.

## Design

Prefill and decode run on the shared engines. Prefill:
[`shared/fused_prefill`](../shared/fused_prefill), model entry `qwen25_3b_q4`
in [`models.py`](../shared/fused_prefill/models.py); the prompt routing is
decided in `shared/fused_prefill/dense.py`, `load()`. Decode:
[`fused_decode`](../../fused_decode), selected with `DECODE_MODEL=qwen2.5-3b`.
The inference driver sets the decode's model itself before importing
`fused_decode.py`, so it cannot run a decode built for another model.

| file | role |
|---|---|
| `qwen25_3b_q4_inference.py` | driver for `gen` and `profile` |
| `qwen25_3b_q4_prefill.py` | per-op prefill driver (`compile-prefill`, `run`, `bench`) |
| `qwen25_3b_q4_weights.py` | Q4_0 bundle loader and dequant |
| `qwen25_3b_q4_requant.py` | packs the bundle's Q4_0 blocks into the decode weight cache |
| `verify_adapter.py` | binds this model to the shared `verify/` runner |
