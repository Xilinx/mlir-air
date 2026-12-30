# Gemma4-E2B (text) Q4NX on NPU2

FastFlowLM's 4-bit `model.q4nx` bundle for Gemma4-E2B, with prefill and decode
on the NPU. The same code runs Gemma4-E4B at `GEMMA4_VARIANT=e4b`; see
[`gemma4_e4b_q4nx`](../gemma4_e4b_q4nx).

## Run

```bash
export PEANO_INSTALL_DIR=/path/to/llvm-aie   # 22.0.0 or newer, see below
make compile               # build the prefill and decode
make run                   # generate on device; gated on the Paris continuation
make ask PROMPT="..."      # one Q&A turn
make fused-prefill         # fused prefill, gated vs the CPU reference
make prefill               # per-op prefill, same gate
make profile               # TTFT and decode tok/s
make verify                # on-device decoder-layer gate, every layer class
make verify-topk           # top-k token-set gate vs the bf16 HF reference
make help                  # everything else
```

The decode needs llvm-aie 22.0.0 or newer. Older versions compile this model
and then return all-NaN from every layer; the build refuses them, and the lit
tests require the `peano_ge22` feature.

## Verification

- `make verify` (`layer-gate` + `layer-gate-shared`) feeds a hidden state
  through the decoder on device, one layer per class, and compares the layer
  output element for element against the numpy reference. A KV-shared layer is
  built together with the layer that owns its cache, and its reference starts
  from the device's own output of that layer (`--prefix-dump`), so only the
  layer under test is scored. It needs no second checkpoint.
- `make run`: greedy from `<bos> The capital of France is` must produce
  `[9079, 236761]` (`' Paris.'`) and then stop on `<end_of_turn>`, the same
  sequence the CPU oracle (`forward_prompt` on the growing prompt) emits. The
  stop is part of the gate because the first token comes from the prefill and
  passes even when the decode is broken.
- `make fused-prefill` and `make prefill` score the whole logit vector against
  `gemma4_e2b_q4nx_weights.forward_prompt`.
- `make verify-topk`, `verify-full` and `diagnosis` use the shared
  [`verify`](../verify) subsystem (`verify_adapter.py`) against the bf16 HF
  checkpoint. The Gemma4 tokenizer adds no `<bos>`, so the adapter sets
  `PROMPT_BOS = 2`; without it both sides go out of distribution.
- `make check` is a CPU-only per-layer gate against FastFlowLM's golden
  activations. It needs an FLM source tree (`FLM_REFERENCE`), which is not
  published.

## Performance

Decode and prefill on the nightly page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` (TTFT and decode tok/s) and `make profile-fused-prefill`
(prefill time at each of `FUSED_LENGTHS`). `make profile` runs with
`--ignore-eos`, because the model answers the Paris prompt in two tokens.

## Model config

`MODEL_SOURCE` defaults to the HF repo
[`FastFlowLM/Gemma4-E2B-IT-NPU2`](https://huggingface.co/FastFlowLM/Gemma4-E2B-IT-NPU2)
and accepts a local directory or file. The repo is ungated and also ships
`tokenizer.json`, `config.json` and `chat_template.jinja`, so the CPU-reference
targets need no second checkpoint.

35 layers, hidden 1536, 8 query heads and 1 KV head (MQA), vocab 262144, final
logit soft-cap 30, attention scale 1.0. Sandwich RMSNorms (eps 1e-6), per-head
QK-norm, a weightless value norm and a GELU-tanh GLU.

Layer type crosses with the KV/FFN regime:

| | own KV, FFN 6144 | shared KV, FFN 12288 |
|---|---|---|
| sliding (head dim 256, window 512, theta 1e4) | 0-3, 5-8, 10-13 | 15-18, 20-23, ... (KV from 13) |
| full (head dim 512, theta 1e6, partial rotary 0.25) | 4, 9, 14 | 19, 24, 29, 34 (KV from 14) |

The last 20 layers have no k/v projection and attend the cache of the last
layer of their own type below layer 15.

Per-layer embeddings (PLE): a second per-token table, 256 wide per layer, is
folded into every layer after the FFN residual. Its input is a projection of
the token embedding, RMS-normed and added to that layer's row of the table.

The bundle carries two codecs: Codec B (I8, packed) for the projections and the
LM head, and int8 group-32 with an f32 per-group scale for the two embedding
tables. `model.per_layer_token_embd.weight` is pre-scaled by `sqrt(256)`.

## Design

The decode runs on [`fused_decode_ple`](../../fused_decode_ple), as
`gemma4-e2b`. The prefill is this model's [`fused_prefill`](fused_prefill) on
the shared [`shared/fused_prefill`](../shared/fused_prefill) device;
`gemma4_e2b_q4nx_prefill.py` is the per-op prefill. PLE and the per-layer class
map are why the decode has an engine of its own. The decode keeps a KV cache
only for the layers that own one, and `seed_kv` in
`gemma4_e2b_q4nx_inference.py` lays the prefill's K/V into it.
