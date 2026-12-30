# Gemma4-E4B (text) Q4NX on NPU2

FastFlowLM's 4-bit `model.q4nx` bundle for Gemma4-E4B, with prefill and decode
on the NPU.

The Makefile targets and lit tests match
[`gemma4_e2b_q4nx`](../gemma4_e2b_q4nx). The Python entry points here run that
directory's code with `GEMMA4_VARIANT=e4b` (`gemma4_e4b_variant.py`), so its
README applies; below is what differs.

## Run

```bash
export PEANO_INSTALL_DIR=/path/to/llvm-aie   # 22.0.0 or newer
make compile               # build the prefill and decode
make run                   # generate on device; gated on the Paris continuation
make profile               # TTFT and decode tok/s
make verify                # on-device decoder-layer gate, one layer per class
make help                  # everything else
```

## Verification

The gates are those of [`gemma4_e2b_q4nx`](../gemma4_e2b_q4nx#verification):

- `make verify`: the decoder layer on device against the numpy reference, one
  layer per class (`GATE_LAYERS`, `GATE_PAIRS`).
- `make run`: greedy from `<bos> The capital of France is` must give
  `[9079, 236761]` (`' Paris.'`) and stop on `<end_of_turn>`, matching the CPU
  oracle (`forward_prompt` on the growing prompt) token for token.
- `make fused-prefill` and `make prefill`: whole-logit cosine against the CPU
  reference.
- `make verify-topk`: top-5 token-set inclusion against the bf16 HF checkpoint.
  `MODEL_CHOICE=google/gemma-4-E4B-it` points it at a local copy.

## Performance

Decode and prefill on the nightly page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` (TTFT and decode tok/s) and `make profile-fused-prefill`.

## Model config

`MODEL_SOURCE` defaults to the HF repo
[`FastFlowLM/Gemma4-E4B-IT-NPU2`](https://huggingface.co/FastFlowLM/Gemma4-E4B-IT-NPU2).

What differs from E2B:

| | E2B | E4B |
|---|---|---|
| hidden | 1536 | 2560 |
| layers (full attention every) | 35 (5th) | 42 (6th) |
| KV heads | 1 (MQA) | 2 (GQA, 4 query heads each) |
| FFN | 6144, 12288 on KV-shared layers | 10240 on every layer |
| KV-shared layers | 15-34 | 24-41 (sliding from 22, full from 23) |

Attention scale: FLM's `gemma4-e4b.h` sets `ATTN_SCALE = 1/sqrt(DH)` where its
E2B header has 1.0. This port uses 1.0 for both, the HF config's `scaling`; the
numpy reference reproduces the bundle with it.

## Design

The decode runs on [`fused_decode_ple`](../../fused_decode_ple), as
`gemma4-e4b`. The prefill is [`fused_prefill`](fused_prefill), a wrapper around
[`gemma4_e2b_q4nx/fused_prefill`](../gemma4_e2b_q4nx/fused_prefill) on the
shared [`shared/fused_prefill`](../shared/fused_prefill) device. Build
artifacts land in this directory.
