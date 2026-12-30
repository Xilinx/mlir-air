# Muse Glimmer 1.5 30B Q4NX on AMD NPU2

Text generation (greedy, batch 1) for the dense Muse Glimmer 1.5 30B on
MLIR-AIR, with the weights FastFlowLM ships in
[`FastFlowLM/Muse-Glimmer-1.5-30B-NPU2`](https://huggingface.co/FastFlowLM/Muse-Glimmer-1.5-30B-NPU2)
(`model.q4nx`). The quantized values are used as supplied; only their device
layout changes. The vision tower is out of scope.

## Run

```bash
make compile                # build the decode and LM head
make compile-fused-prefill  # build the prefill
make run                    # greedy decode of PROMPT, checked against the reference
make verify                 # each stage alone, the prefill, then run
make profile                # TTFT and decode throughput
make profile-prefill CTX=4000
```

## Verification

`make verify` checks a sliding-window and a full-attention decode layer and the
LM head alone against the CPU reference, then the prefill of a `LONG_LEN`-token
prompt (the last position's logits), then a full `make run`, whose greedy
output must equal the reference's.

## Performance

Locally, `make profile` reports TTFT and decode throughput,
`make profile-prefill CTX=<n>` times the prefill of an `n`-token prompt, and
`make profile-fused-prefill` times it at each of `FUSED_LENGTHS`.

## Model config

| | |
|---|---|
| layers | 52: three sliding-window layers (window 2048, RoPE theta 5e5), then a full-attention one without RoPE (layer % 4 == 3) |
| attention | 32 query heads, 2 KV heads, head dim 128, q / k RMSNorm (q scaled by 3.87), a gate on the attention output |
| MLP | dense SiLU GLU, intermediate 19968 |
| norms | four per layer (input, post-attention, pre- and post-feedforward; the post norms' eps 1e-8), eps 1e-5 |
| hidden / vocab | 6656 / 202048, a Q4_K LM head, logits soft-capped at 20 |

`muse_glimmer15_30b_q4nx_weights.py` reads the bundle from `MUSE_FLM_DIR` or
`Q4NX_MODEL_SOURCE` (a `model.q4nx` or a directory holding it), else from the
Hub at the revision pinned there, checking its sha256. Every projection and the
LM head are Q4_K in blocks of 32 rows x 256 columns (4736 bytes); the embedding
is bf16.

## Design

The decode is this model's own module,
[`muse_glimmer15_30b_q4nx_decode.py`](muse_glimmer15_30b_q4nx_decode.py), with
the LM head in [`lm_head.py`](lm_head.py); the module header describes the tile
map. The prefill is [`prefill.py`](prefill.py): this model's weights, norms and
attention hooks on the run-time shape GEMM prefill of
[`shared/fused_prefill/rt_prefill.py`](../shared/fused_prefill/rt_prefill.py)
(the model's shape is in `rt_models.py`). The prefill hands the KV cache to the
decode, whose LM head gives the first token.
